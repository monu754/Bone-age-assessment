from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT_DIR / "model" / "bone_age_model.keras"
DEFAULT_MANIFEST_DIR = ROOT_DIR / "data" / "manifests"


def _finite_float_or_none(value) -> float | None:
    """Convert numeric metadata to a JSON-safe finite float."""
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


@lru_cache(maxsize=4)
def load_assessment_model(model_path: str):
    from bone_age.runtime import configure_tensorflow_runtime

    configure_tensorflow_runtime()
    import tensorflow as tf

    resolved_model_path = Path(model_path)
    if not resolved_model_path.exists():
        raise FileNotFoundError(f"Model file not found: {resolved_model_path}")

    model = tf.keras.models.load_model(resolved_model_path)
    output_names = set(getattr(model, "output_names", []))
    required_outputs = {"boneage_months", "sex_probability"}
    if not required_outputs.issubset(output_names):
        raise ValueError(
            "The saved model is from the older architecture and does not infer sex "
            "from the image. Retrain the model with the updated codebase and try "
            "again."
        )
    return model


def _validate_image_path(image_path: Path) -> None:
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    suffix = image_path.suffix.lower()
    supported_suffixes = {".png", ".jpg", ".jpeg", ".dcm", ".bmp"}
    if suffix not in supported_suffixes:
        raise ValueError(f"Unsupported image format: {suffix or 'unknown'}")

    if suffix == ".dcm":
        try:
            import pydicom
        except ImportError as exc:
            raise ImportError("pydicom is required for DICOM upload support.") from exc
        try:
            pydicom.dcmread(str(image_path), force=True)
        except Exception as exc:
            raise ValueError(f"Invalid DICOM file: {image_path}") from exc
        return

    try:
        with Image.open(image_path) as handle:
            handle.verify()
    except Exception as exc:
        raise ValueError(f"Invalid image file: {image_path}") from exc


def assess_image(
    image_path: Path,
    *,
    model_path: Path | None = None,
    manifest_dir: Path | None = None,
    compare_actual: bool = False,
    mongo_settings=None,
    original_filename: str | None = None,
) -> dict:
    from bone_age.modeling import assessment_dataset
    from bone_age.modeling import model_input_size
    from bone_age.modeling import preprocessing_config_for_model
    from bone_age.modeling import predict_with_tta

    resolved_model_path = (model_path or DEFAULT_MODEL_PATH).resolve()
    resolved_image_path = image_path.resolve()

    _validate_image_path(resolved_image_path)

    model = load_assessment_model(str(resolved_model_path))
    ds = assessment_dataset(
        image_path=resolved_image_path,
        image_size=model_input_size(model),
        preprocessing_config=preprocessing_config_for_model(model),
    )
    features = next(iter(ds))
    outputs = predict_with_tta(model, features)

    assessment_value = _finite_float_or_none(outputs["boneage_months"].numpy()[0][0])
    sex_probability = _finite_float_or_none(outputs["sex_probability"].numpy()[0][0])
    if assessment_value is None or sex_probability is None:
        raise ValueError(
            "The model returned a non-finite prediction for this image. "
            "No assessment was saved."
        )
    assessed_sex = "male" if sex_probability >= 0.5 else "female"
    confidence = max(sex_probability, 1.0 - sex_probability) * 100.0

    assessment = {
      "image_path": str(resolved_image_path),
      "model_path": str(resolved_model_path),
      "assessed_boneage_months": assessment_value,
      "assessed_sex": assessed_sex,
      "assessed_sex_probability_male": sex_probability,
      "assessment_confidence_percent": float(confidence),
    }

    # Grad-CAM is generated after the prediction from a separate forward/gradient
    # pass, so it cannot alter the values returned above.
    from bone_age.gradcam import generate_gradcam

    # If the model belongs to a smoke/test run, keep Grad-CAM outputs isolated.
    gradcam_output_dir = DEFAULT_MODEL_PATH.parent / "gradcam"
    if resolved_model_path.is_relative_to(DEFAULT_MODEL_PATH.parent / "test-artifacts"):
        gradcam_output_dir = resolved_model_path.parent / "gradcam"

    assessment["gradcam"] = generate_gradcam(
        model,
        features,
        resolved_image_path,
        output_dir=gradcam_output_dir,
    )

    if compare_actual:
        from bone_age.cli import _lookup_actual_for_image

        actual_record = _lookup_actual_for_image(
            image_path=resolved_image_path,
            manifest_dir=(manifest_dir or DEFAULT_MANIFEST_DIR),
            mongo_settings=mongo_settings,
            original_filename=original_filename,
        )
        if actual_record is None:
            assessment["actual_comparison"] = {
                "found": False,
                "message": "No ground-truth record was found for this image.",
            }
        else:
            actual_boneage = _finite_float_or_none(actual_record.get("boneage_months"))
            actual_sex = actual_record.get("sex")
            if actual_boneage is None:
                assessment["actual_comparison"] = {
                    "found": False,
                    "record_found": True,
                    "split": actual_record.get("split"),
                    "image_id": str(actual_record.get("image_id")),
                    "actual_sex": actual_sex,
                    "message": (
                        "The matching annotation contains no bone-age label, "
                        "so prediction error cannot be calculated."
                    ),
                }
                return assessment

            comparison = {
                "found": True,
                "record_found": True,
                "split": actual_record.get("split"),
                "image_id": str(actual_record.get("image_id")),
                "actual_boneage_months": actual_boneage,
                "actual_sex": actual_sex,
            }
            comparison["absolute_error_months"] = abs(
                assessment_value - actual_boneage
            )
            if actual_sex in {"male", "female"}:
                comparison["sex_match"] = actual_sex == assessed_sex
            assessment["actual_comparison"] = comparison

    return assessment


def json_ready_assessment(assessment: dict) -> str:
    return json.dumps(assessment, indent=2)
