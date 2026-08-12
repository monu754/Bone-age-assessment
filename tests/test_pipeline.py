from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from bone_age.cli import ROOT_DIR
from bone_age.data import DatasetPaths, write_manifests
from bone_age.modeling import dataframe_to_dataset, build_model
from bone_age.service import assess_image


def test_manifest_preparation_creates_expected_files(tmp_path):
    outputs = write_manifests(
        DatasetPaths(dataset_dir=ROOT_DIR / "rsna-bone-age", manifest_dir=tmp_path)
    )

    assert (tmp_path / "training.csv").exists()
    assert (tmp_path / "validation.csv").exists()
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "rsna_bone_age_all.csv").exists()
    assert set(outputs) >= {"all", "training", "validation", "summary"}

    summary = pd.read_csv(tmp_path / "summary.csv")
    assert summary["split"].isin(["training", "validation", "test"]).all()
    assert summary["samples"].ge(1).all()


def test_model_save_and_reload_produces_stable_predictions(tmp_path):
    model = build_model(learning_rate=1e-4, backbone_trainable=False, weights_source="none")
    image = np.zeros((1, 384, 384, 3), dtype=np.float32)
    features = {"image": image}
    outputs_before = model(features, training=False)

    model_path = tmp_path / "smoke_model.keras"
    model.save(model_path)
    reloaded = tf.keras.models.load_model(model_path, compile=False)
    outputs_after = reloaded(features, training=False)

    for name in ("boneage_months", "sex_probability"):
        np.testing.assert_allclose(
            outputs_before[name].numpy(),
            outputs_after[name].numpy(),
            atol=1e-6,
            rtol=1e-6,
        )

    assert np.isfinite(outputs_before["boneage_months"].numpy()).all()
    assert np.isfinite(outputs_before["sex_probability"].numpy()).all()


def test_assessment_pipeline_returns_numeric_outputs():
    image_path = ROOT_DIR / "rsna-bone-age/validation/img/10018.png"
    assessment = assess_image(
        image_path,
        model_path=ROOT_DIR / "model/bone_age_model.keras",
        manifest_dir=ROOT_DIR / "data/manifests",
        compare_actual=True,
        original_filename=image_path.name,
    )

    assert assessment["assessed_boneage_months"] >= 0
    assert 0.0 <= assessment["assessed_sex_probability_male"] <= 1.0
    assert np.isfinite(assessment["assessment_confidence_percent"])
    assert assessment["gradcam"]["original_path"].endswith("original.png")
