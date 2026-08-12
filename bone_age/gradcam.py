"""Grad-CAM generation for multitask bone-age assessment models.

This module is deliberately inference-only: it never mutates, recompiles, or
otherwise changes the supplied Keras model.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_GRADCAM_DIR = ROOT_DIR / "model" / "gradcam"


def _iter_nested_models(layer: tf.keras.layers.Layer):
    """Yield nested Keras models, deepest first, without yielding duplicates."""
    if not isinstance(layer, tf.keras.Model):
        return
    for child in reversed(layer.layers):
        yield from _iter_nested_models(child)
    yield layer


def find_last_convolutional_feature_layer(
    model: tf.keras.Model,
) -> tuple[tf.keras.Model, str]:
    """Find the last convolution and its connected rank-4 feature-map model.

    Application backbones are nested Functional models. Their internal Conv2D
    tensors are not always directly connected to the outer model graph in Keras
    3, so Grad-CAM uses the enclosing backbone output: the final convolutional
    feature map consumed by the prediction head.
    """
    for layer in reversed(model.layers):
        for candidate in _iter_nested_models(layer):
            conv_layers = [
                child
                for child in candidate.layers
                if isinstance(child, tf.keras.layers.Conv2D)
            ]
            output_shape = getattr(candidate.output, "shape", ())
            if conv_layers and len(output_shape) == 4:
                return candidate, conv_layers[-1].name
    raise ValueError("Could not find a convolutional feature map for Grad-CAM.")


def _connected_feature_tensor(feature_layer: tf.keras.Model) -> tf.Tensor:
    """Return the feature tensor from the layer's call in the outer model graph."""
    if not feature_layer._inbound_nodes:
        raise ValueError("The Grad-CAM feature layer is not connected to the model.")
    output_tensors = feature_layer._inbound_nodes[-1].output_tensors
    return output_tensors[0]


def _normalize_heatmap(heatmap: tf.Tensor) -> np.ndarray:
    heatmap = tf.nn.relu(heatmap)
    maximum = tf.reduce_max(heatmap)
    if not bool(tf.math.is_finite(maximum).numpy()) or float(maximum.numpy()) <= 0:
        return np.zeros(heatmap.shape, dtype=np.float32)
    normalized = heatmap / maximum
    normalized = normalized.numpy().astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("Grad-CAM produced non-finite heatmap values.")
    return np.clip(normalized, 0.0, 1.0)


def generate_gradcam(
    model: tf.keras.Model,
    features: dict[str, tf.Tensor],
    original_image_path: Path,
    *,
    output_dir: Path = DEFAULT_GRADCAM_DIR,
    target_output: str = "boneage_months",
) -> dict[str, str]:
    """Create original, heatmap, and aligned overlay PNG files for one image."""
    feature_layer, last_conv_name = find_last_convolutional_feature_layer(model)
    if target_output not in model.output_names:
        raise ValueError(f"Model does not have the '{target_output}' output.")

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[_connected_feature_tensor(feature_layer), model.outputs],
        name="gradcam_feature_extractor",
    )
    target_index = model.output_names.index(target_output)
    with tf.GradientTape() as tape:
        feature_maps, outputs = grad_model(features, training=False)
        target = outputs[target_index][:, 0]
    gradients = tape.gradient(target, feature_maps)
    if gradients is None:
        raise ValueError("Grad-CAM could not calculate gradients for the feature map.")

    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(feature_maps[0] * pooled_gradients, axis=-1)
    normalized_heatmap = _normalize_heatmap(heatmap)

    original_bgr = cv2.imread(str(original_image_path), cv2.IMREAD_COLOR)
    if original_bgr is None:
        raise ValueError(f"Grad-CAM could not read image: {original_image_path}")
    height, width = original_bgr.shape[:2]
    resized_heatmap = cv2.resize(normalized_heatmap, (width, height), interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(resized_heatmap).all():
        raise ValueError("Grad-CAM resized heatmap contains non-finite values.")

    heatmap_uint8 = np.uint8(np.clip(resized_heatmap * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay_bgr = cv2.addWeighted(original_bgr, 0.60, heatmap_bgr, 0.40, 0.0)

    output_dir.mkdir(parents=True, exist_ok=True)
    original_path = output_dir / "original.png"
    heatmap_path = output_dir / "heatmap.png"
    overlay_path = output_dir / "overlay.png"
    for path, image in (
        (original_path, original_bgr),
        (heatmap_path, heatmap_bgr),
        (overlay_path, overlay_bgr),
    ):
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Could not write Grad-CAM image: {path}")

    return {
        "target_output": target_output,
        "feature_layer": feature_layer.name,
        "last_convolutional_layer": last_conv_name,
        "original_path": str(original_path.resolve()),
        "heatmap_path": str(heatmap_path.resolve()),
        "overlay_path": str(overlay_path.resolve()),
        "image_width": width,
        "image_height": height,
    }
