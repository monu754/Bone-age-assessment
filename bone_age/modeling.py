from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras import layers
from tensorflow.keras import losses
from tensorflow.keras import metrics
from tensorflow.keras import models
from tensorflow.keras import optimizers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet import preprocess_input


IMG_SIZE = 384


def _read_image_array_from_path(image_path: str | os.PathLike[str]) -> np.ndarray:
    """Load PNG/JPEG images and DICOM files into a 3-channel uint8 array."""
    import cv2

    path = Path(image_path)
    suffix = path.suffix.lower()

    if suffix == ".dcm":
        try:
            import pydicom
        except ImportError as exc:
            raise ImportError("pydicom is required to read DICOM files.") from exc

        dataset = pydicom.dcmread(str(path), force=True)
        pixel_array = np.asarray(dataset.pixel_array)
        if pixel_array is None:
            raise ValueError(f"DICOM file has no pixel data: {path}")
        if pixel_array.ndim == 2:
            pixel_array = np.repeat(pixel_array[..., np.newaxis], 3, axis=-1)
        elif pixel_array.ndim == 3 and pixel_array.shape[-1] == 1:
            pixel_array = np.repeat(pixel_array, 3, axis=-1)
        elif pixel_array.ndim == 3 and pixel_array.shape[-1] >= 3:
            pixel_array = pixel_array[..., :3]

        if pixel_array.dtype != np.uint8:
            pixel_array = np.clip(pixel_array, 0, 255).astype(np.uint8)
        return pixel_array

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _decode_image_tensor(image_path) -> np.ndarray:
    if isinstance(image_path, (bytes, bytearray)):
        image_path = image_path.decode("utf-8")
    elif hasattr(image_path, "numpy"):
        image_path = image_path.numpy().decode("utf-8")
    return _read_image_array_from_path(str(image_path))


def _env_enabled(name: str, default: bool = True) -> bool:
    return os.getenv(name, str(int(default))).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ImagePreprocessingConfig:
    """Per-image X-ray preprocessing shared by training and inference."""

    enable_clahe: bool = _env_enabled("BONE_AGE_ENABLE_CLAHE")
    enable_hand_crop: bool = _env_enabled("BONE_AGE_ENABLE_HAND_CROP")
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8


DEFAULT_PREPROCESSING_CONFIG = ImagePreprocessingConfig()
LEGACY_PREPROCESSING_CONFIG = ImagePreprocessingConfig(
    enable_clahe=False,
    enable_hand_crop=False,
)


def _preprocess_xray_numpy(image: np.ndarray, config: ImagePreprocessingConfig) -> np.ndarray:
    """Crop and contrast-normalize one X-ray, falling back safely on failure."""
    try:
        import cv2

        image = np.asarray(image)
        if image.ndim != 3 or image.shape[-1] != 3:
            return image.astype(np.float32)

        gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        processed = gray

        if config.enable_hand_crop:
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            _, mask = cv2.threshold(
                blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            coordinates = cv2.findNonZero(mask)
            if coordinates is not None:
                x, y, width, height = cv2.boundingRect(coordinates)
                image_height, image_width = gray.shape
                if width * height >= 0.03 * image_height * image_width:
                    padding = max(4, int(0.03 * max(image_height, image_width)))
                    x0, y0 = max(0, x - padding), max(0, y - padding)
                    x1 = min(image_width, x + width + padding)
                    y1 = min(image_height, y + height + padding)
                    processed = processed[y0:y1, x0:x1]

        if config.enable_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=config.clahe_clip_limit,
                tileGridSize=(config.clahe_grid_size, config.clahe_grid_size),
            )
            processed = clahe.apply(processed)

        return np.repeat(processed[..., np.newaxis], 3, axis=-1).astype(np.float32)
    except Exception:
        return np.asarray(image, dtype=np.float32)


def preprocess_xray_image(
    image: tf.Tensor,
    config: ImagePreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
) -> tf.Tensor:
    """Apply deterministic per-image X-ray preprocessing for every pipeline."""
    if not (config.enable_clahe or config.enable_hand_crop):
        return tf.cast(image, tf.float32)
    processed = tf.numpy_function(
        partial(_preprocess_xray_numpy, config=config), [image], tf.float32
    )
    processed.set_shape((None, None, 3))
    return processed


def decode_example(
    image_path,
    boneage_months=None,
    sex_code=None,
    *,
    image_size: int = IMG_SIZE,
    preprocessing_config: ImagePreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
):
    image = tf.numpy_function(
        _decode_image_tensor,
        [image_path],
        tf.uint8,
    )
    image.set_shape((None, None, 3))
    image = preprocess_xray_image(image, preprocessing_config)
    image = tf.image.resize(image, (image_size, image_size))
    image = tf.cast(image, tf.float32)

    features = {"image": image}

    if boneage_months is None or sex_code is None:
        return features

    labels = {
        "boneage_months": tf.cast(boneage_months, tf.float32),
        "sex_probability": tf.reshape(tf.cast(sex_code, tf.float32), (1,)),
    }
    return features, labels


def decode_assessment_example(
    image_path,
    *,
    image_size: int = IMG_SIZE,
    preprocessing_config: ImagePreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
):
    return decode_example(
        image_path,
        image_size=image_size,
        preprocessing_config=preprocessing_config,
    )


def _dataframe_generator(df):
    for row in df.itertuples(index=False):
        yield (
            str(row.image_path),
            np.float32(row.boneage_months),
            np.float32(row.sex_code),
        )


def dataframe_to_dataset(
    df,
    batch_size: int,
    training: bool,
    *,
    image_size: int = IMG_SIZE,
    preprocessing_config: ImagePreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
):
    ds = tf.data.Dataset.from_generator(
        lambda: _dataframe_generator(df),
        output_signature=(
            tf.TensorSpec(shape=(), dtype=tf.string),
            tf.TensorSpec(shape=(), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.float32),
        ),
    )

    ds = ds.map(
        partial(
            decode_example,
            image_size=image_size,
            preprocessing_config=preprocessing_config,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if training:
        ds = ds.shuffle(buffer_size=min(len(df), 4096), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def assessment_dataset(
    image_path: Path,
    *,
    image_size: int = IMG_SIZE,
    preprocessing_config: ImagePreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
):
    ds = tf.data.Dataset.from_tensor_slices([str(image_path.resolve())])
    ds = ds.map(
        partial(
            decode_assessment_example,
            image_size=image_size,
            preprocessing_config=preprocessing_config,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return ds.batch(1)


def set_backbone_trainable(model: Model, trainable: bool) -> None:
    backbone = None
    for layer_name in ("backbone", "efficientnetv2-s", "resnet50"):
        try:
            backbone = model.get_layer(layer_name)
            break
        except ValueError:
            continue

    if backbone is None:
        raise ValueError(
            "Could not find the image backbone layer in the saved model."
        )

    backbone.trainable = trainable


def compile_model(
    model: Model,
    learning_rate: float,
    boneage_loss_weight: float = 1.0,
    sex_loss_weight: float = 0.05,
) -> None:
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss={
            "boneage_months": losses.Huber(delta=12.0),
            "sex_probability": losses.BinaryCrossentropy(label_smoothing=0.02),
        },
        loss_weights={
            "boneage_months": boneage_loss_weight,
            "sex_probability": sex_loss_weight,
        },
        metrics={
            "boneage_months": [
                metrics.MeanAbsoluteError(name="mae"),
                metrics.RootMeanSquaredError(name="rmse"),
            ],
            "sex_probability": [
                metrics.BinaryAccuracy(name="accuracy"),
                metrics.AUC(name="auc"),
            ],
        },
    )


def model_input_size(model: Model) -> int:
    """Return the square input resolution expected by a saved multitask model."""
    input_shape = model.input_shape
    if isinstance(input_shape, dict):
        input_shape = input_shape.get("image")
    if not input_shape or len(input_shape) != 4:
        raise ValueError("Saved model must have a rank-4 image input.")

    height, width = input_shape[1:3]
    if not isinstance(height, int) or height != width:
        raise ValueError("Saved model must have a fixed square image input.")
    return height


def preprocessing_config_for_model(model: Model) -> ImagePreprocessingConfig:
    """Keep legacy ResNet models on their original raw-resize input contract."""
    try:
        model.get_layer("resnet50")
    except ValueError:
        return DEFAULT_PREPROCESSING_CONFIG
    return LEGACY_PREPROCESSING_CONFIG


def tta_enabled() -> bool:
    """Return whether deterministic test-time augmentation is enabled."""
    return _env_enabled("BONE_AGE_ENABLE_TTA", default=False)


def _rotate_batch(images: tf.Tensor, degrees: float) -> tf.Tensor:
    radians = degrees * math.pi / 180.0
    cosine, sine = math.cos(radians), math.sin(radians)
    height = tf.cast(tf.shape(images)[1], tf.float32)
    width = tf.cast(tf.shape(images)[2], tf.float32)
    center_x, center_y = (width - 1.0) / 2.0, (height - 1.0) / 2.0
    translate_x = center_x - cosine * center_x - sine * center_y
    translate_y = center_y + sine * center_x - cosine * center_y
    transform = tf.stack(
        [
            tf.constant(cosine, dtype=tf.float32),
            tf.constant(sine, dtype=tf.float32),
            translate_x,
            tf.constant(-sine, dtype=tf.float32),
            tf.constant(cosine, dtype=tf.float32),
            translate_y,
            tf.constant(0.0, dtype=tf.float32),
            tf.constant(0.0, dtype=tf.float32),
        ]
    )
    transforms = tf.repeat(transform[tf.newaxis, :], tf.shape(images)[0], axis=0)
    return tf.raw_ops.ImageProjectiveTransformV3(
        images=images,
        transforms=transforms,
        output_shape=tf.shape(images)[1:3],
        interpolation="BILINEAR",
        fill_mode="REFLECT",
        fill_value=0.0,
    )


def predict_with_tta(model: Model, features: dict[str, tf.Tensor]) -> dict[str, tf.Tensor]:
    """Average original, ±5° rotation, and slightly brighter predictions."""
    images = features["image"]
    if not tta_enabled():
        return model(features, training=False)

    variants = tf.concat(
        [
            images,
            _rotate_batch(images, 5.0),
            _rotate_batch(images, -5.0),
            tf.clip_by_value(images * 1.05, 0.0, 255.0),
        ],
        axis=0,
    )
    outputs = model({"image": variants}, training=False)
    batch_size = tf.shape(images)[0]
    return {
        name: tf.reduce_mean(
            tf.reshape(value, (4, batch_size, -1)), axis=0
        )
        for name, value in outputs.items()
    }


def build_model(
    learning_rate: float = 3e-4,
    backbone_trainable: bool = False,
    weights_source: str = "imagenet",
    boneage_loss_weight: float = 1.0,
    sex_loss_weight: float = 0.05,
    enable_augmentation: bool = True,
) -> Model:
    image_input = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")

    if weights_source not in {"none", "imagenet"}:
        raise ValueError("weights_source must be 'none' or 'imagenet'")

    if enable_augmentation:
        augmenter = models.Sequential(
            [
                layers.RandomRotation(0.08),
                layers.RandomZoom(0.12),
                layers.RandomTranslation(0.08, 0.08),
                layers.RandomContrast(0.12),
            ],
            name="augmentation",
        )
        x = augmenter(image_input)
    else:
        x = image_input

    x = preprocess_input(x)

    if weights_source == "imagenet":
        try:
            backbone = ResNet50(
                weights="imagenet",
                include_top=False,
                input_shape=(IMG_SIZE, IMG_SIZE, 3),
            )
        except Exception as exc:
            print(
                "Falling back to randomly initialized ResNet50 because ImageNet weights "
                f"could not be loaded: {exc}"
            )
            backbone = ResNet50(
                weights=None,
                include_top=False,
                input_shape=(IMG_SIZE, IMG_SIZE, 3),
            )
    else:
        backbone = ResNet50(
            weights=None,
            include_top=False,
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
        )

    backbone.trainable = backbone_trainable

    x = backbone(x)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.BatchNormalization(name="shared_batch_norm")(x)
    x = layers.Dropout(0.25, name="shared_dropout")(x)
    shared = layers.Dense(512, activation="relu", name="shared_dense")(x)
    shared = layers.BatchNormalization(name="shared_dense_bn")(shared)
    shared = layers.Dropout(0.3, name="shared_dense_dropout")(shared)

    sex_head = layers.Dense(128, activation="relu", name="sex_dense")(shared)
    sex_head = layers.Dropout(0.1, name="sex_dropout")(sex_head)
    sex_output = layers.Dense(1, activation="sigmoid", name="sex_probability")(sex_head)

    # Bone age standards differ by sex, so let the regression head condition on
    # the model's learned sex representation instead of predicting each task in isolation.
    boneage_input = layers.Concatenate(name="boneage_with_sex_context")(
        [shared, sex_head, sex_output]
    )
    boneage_head = layers.Dense(256, activation="relu", name="boneage_dense")(boneage_input)
    boneage_head = layers.Dropout(0.2, name="boneage_dropout")(boneage_head)
    boneage_output = layers.Dense(1, name="boneage_months")(boneage_head)

    model = Model(
        inputs={"image": image_input},
        outputs={
            "boneage_months": boneage_output,
            "sex_probability": sex_output,
        },
    )
    compile_model(
        model,
        learning_rate=learning_rate,
        boneage_loss_weight=boneage_loss_weight,
        sex_loss_weight=sex_loss_weight,
    )
    return model
