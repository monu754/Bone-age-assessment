from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "model"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
DEFAULT_DATASET_DIR = ROOT_DIR / "rsna-bone-age"
DEFAULT_MANIFEST_DIR = ROOT_DIR / "data" / "manifests"


def _configure_tensorflow_runtime():
    from bone_age.runtime import configure_tensorflow_runtime

    configure_tensorflow_runtime()


def _report_tensorflow_devices() -> None:
    from bone_age.runtime import report_tensorflow_devices

    report_tensorflow_devices()


def _ensure_multitask_model(model):
    output_names = set(getattr(model, "output_names", []))
    required_outputs = {"boneage_months", "sex_probability"}
    if not required_outputs.issubset(output_names):
        raise ValueError(
            "The saved model is from the older architecture and does not infer sex "
            "from the image. Retrain the model with the updated codebase and try "
            "again."
        )


def _build_training_callbacks(csv_path: Path, checkpoint_dir: Path = CHECKPOINT_DIR, tb_log_dir: Path | None = None):
    import tensorflow as tf
    import time

    class LearningRateLogger(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if logs is not None and self.model is not None:
                logs["learning_rate"] = float(
                    tf.keras.backend.get_value(self.model.optimizer.learning_rate)
                )

    class SaveModelWithMetadata(tf.keras.callbacks.Callback):
        def __init__(self, filepath: str, monitor: str | None = None, mode: str = "min", save_best_only: bool = False):
            super().__init__()
            self.filepath = filepath
            self.monitor = monitor
            self.mode = mode
            self.save_best_only = save_best_only
            self.best = None

        def on_train_begin(self, logs=None):
            if self.monitor is None:
                return
            if self.mode == "min":
                self.best = float("inf")
            else:
                self.best = -float("inf")

        def _should_save(self, logs):
            if not self.save_best_only or self.monitor is None:
                return True
            val = logs.get(self.monitor)
            if val is None:
                return False
            if self.mode == "min":
                if val < self.best:
                    self.best = val
                    return True
                return False
            else:
                if val > self.best:
                    self.best = val
                    return True
                return False

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            start_offset = getattr(self, "_start_epoch_offset", 0)
            completed_epochs = start_offset + int(epoch) + 1
            if self._should_save(logs):
                # Save model and write metadata alongside it.
                self.model.save(self.filepath)
                _write_model_metadata(
                    self.model,
                    Path(self.filepath),
                    completed_epochs=completed_epochs,
                    learning_rate=float(tf.keras.backend.get_value(self.model.optimizer.learning_rate)) if getattr(self.model, "optimizer", None) is not None else None,
                    training_stage=("head_warmup" if not _backbone_is_trainable(self.model) else "full_fine_tune"),
                    checkpoint_dir=checkpoint_dir,
                )

    def _backbone_is_trainable(model):
        try:
            b = None
            for layer_name in ("backbone", "efficientnetv2-s", "resnet50"):
                try:
                    b = model.get_layer(layer_name)
                    break
                except ValueError:
                    continue
            return bool(getattr(b, "trainable", False))
        except Exception:
            return False

    def _write_model_metadata(model, model_path: Path, *, completed_epochs: int | None = None, learning_rate: float | None = None, training_stage: str | None = None, checkpoint_dir: Path | None = None):
        meta = {}
        try:
            backbone_name = None
            for layer_name in ("efficientnetv2-s", "resnet50", "backbone"):
                try:
                    model.get_layer(layer_name)
                    backbone_name = layer_name
                    break
                except Exception:
                    continue
            meta["backbone_name"] = backbone_name
            meta["backbone_trainable"] = _backbone_is_trainable(model)
        except Exception:
            meta["backbone_name"] = None
            meta["backbone_trainable"] = None
        if completed_epochs is not None:
            meta["completed_epochs"] = int(completed_epochs)
        if learning_rate is not None:
            meta["learning_rate"] = float(learning_rate)
        if training_stage is not None:
            meta["training_stage"] = training_stage

        # Trainable variable names and count
        try:
            names = [v.name.rsplit(":", 1)[0] for v in model.trainable_variables]
            meta["trainable_variable_count"] = len(names)
            meta["trainable_variable_names"] = names
        except Exception:
            meta["trainable_variable_count"] = None
            meta["trainable_variable_names"] = None

        meta["timestamp"] = time.time()
        try:
            # Prefer canonical .json metadata filename next to the checkpoint
            json_path = (Path(str(model_path)).with_suffix(".json"))
            json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            if str(model_path).endswith(".keras"):
                (Path(str(model_path)).with_suffix(Path(str(model_path)).suffix + ".metadata.json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except Exception:
            pass

    return [
        SaveModelWithMetadata(filepath=str(checkpoint_dir / "best_model.keras"), monitor="val_boneage_months_mae", mode="min", save_best_only=True),
        SaveModelWithMetadata(filepath=str(checkpoint_dir / "latest_model.keras"), save_best_only=False),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_boneage_months_mae",
            patience=4,
            mode="min",
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_boneage_months_mae",
            factor=0.5,
            patience=2,
            mode="min",
            min_lr=1e-6,
        ),
        LearningRateLogger(),
        tf.keras.callbacks.CSVLogger(str(csv_path), append=False),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(tb_log_dir or (MODEL_DIR / "tensorboard")),
            histogram_freq=1,
            update_freq="epoch",
            profile_batch=0,
        ),
    ]


def _history_frame(history, stage_name: str, start_epoch: int):
    import pandas as pd

    frame = pd.DataFrame(history.history)
    frame.insert(0, "epoch", range(start_epoch, start_epoch + len(frame)))
    frame.insert(1, "stage", stage_name)
    return frame


def _read_checkpoint_metadata(resume_path: Path) -> dict:
    """Read checkpoint metadata, supporting legacy formats and normalizing keys.

    Returns a dict with canonical keys including: completed_epochs (int),
    backbone_trainable (bool), training_stage (str), learning_rate (float),
    trainable_variable_count (int), trainable_variable_names (list).
    """
    candidates = [resume_path.with_suffix('.json'), resume_path.with_suffix(resume_path.suffix + '.metadata.json')]
    meta = {}
    for cand in candidates:
        if cand.exists():
            try:
                meta = json.loads(cand.read_text(encoding='utf-8'))
                break
            except Exception:
                meta = {}

    # Backwards-compatibility
    if 'completed_epochs' not in meta and 'epoch' in meta:
        try:
            meta['completed_epochs'] = int(meta.get('epoch'))
        except Exception:
            meta['completed_epochs'] = 0
    if 'training_stage' not in meta and 'stage_name' in meta:
        meta['training_stage'] = meta.get('stage_name')

    return meta


def _save_evaluation_artifacts(model, dataset, model_path: Path, split: str, artifact_root: Path | None = None) -> dict:
    """Save regression diagnostics without changing the evaluation CLI contract."""
    import matplotlib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    actual_values, predicted_values, actual_sex, predicted_sex = [], [], [], []
    for features, labels in dataset:
        outputs = model(features, training=False)
        actual_values.extend(labels["boneage_months"].numpy().reshape(-1).tolist())
        predicted_values.extend(outputs["boneage_months"].numpy().reshape(-1).tolist())
        actual_sex.extend(labels["sex_probability"].numpy().reshape(-1).tolist())
        predicted_sex.extend(outputs["sex_probability"].numpy().reshape(-1).tolist())

    actual = np.asarray(actual_values, dtype=np.float32)
    predicted = np.asarray(predicted_values, dtype=np.float32)
    residual = predicted - actual
    diagnostics = {
        "mae_months": float(mean_absolute_error(actual, predicted)),
        "rmse_months": float(mean_squared_error(actual, predicted) ** 0.5),
        "median_absolute_error_months": float(median_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
        "samples": int(len(actual)),
    }

    artifact_dir = (artifact_root or MODEL_DIR) / "evaluations"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{model_path.stem}_{split}"
    pd.DataFrame(
        {
            "actual_boneage_months": actual,
            "predicted_boneage_months": predicted,
            "residual_months": residual,
            "actual_sex_code": actual_sex,
            "predicted_sex_probability": predicted_sex,
        }
    ).to_csv(artifact_dir / f"{prefix}_predictions.csv", index=False)
    (artifact_dir / f"{prefix}_metrics.json").write_text(
        json.dumps(diagnostics, indent=2, allow_nan=False), encoding="utf-8"
    )

    figure, axis = plt.subplots(figsize=(6, 6))
    axis.scatter(actual, predicted, alpha=0.5)
    limits = [float(min(actual.min(), predicted.min())), float(max(actual.max(), predicted.max()))]
    axis.plot(limits, limits, "r--")
    axis.set(xlabel="Actual bone age (months)", ylabel="Predicted bone age (months)", title="Bone-age predictions")
    figure.tight_layout()
    figure.savefig(artifact_dir / f"{prefix}_scatter.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(residual, bins=min(30, max(5, len(residual))), alpha=0.8)
    axis.axvline(0, color="r", linestyle="--")
    axis.set(xlabel="Residual (predicted - actual months)", ylabel="Samples", title="Bone-age residual distribution")
    figure.tight_layout()
    figure.savefig(artifact_dir / f"{prefix}_residuals.png", dpi=150)
    plt.close(figure)
    return diagnostics


def _load_manifest_frame(manifest_dir: Path, split: str, mongo_settings):
    from bone_age.data import load_split_manifest
    from bone_age.mongodb import load_split_manifest_from_mongodb

    if mongo_settings:
        return load_split_manifest_from_mongodb(mongo_settings, split)
    return load_split_manifest(manifest_dir, split)


def _lookup_actual_for_image(image_path: Path, manifest_dir: Path, mongo_settings, original_filename: str | None = None):
    from bone_age.data import load_split_manifest
    from bone_age.mongodb import find_manifest_record_for_image

    resolved_image_path = str(image_path.resolve())

    if mongo_settings:
        return find_manifest_record_for_image(mongo_settings, image_path, original_filename)

    for split in ("training", "validation", "test"):
        manifest_path = manifest_dir / f"{split}.csv"
        if not manifest_path.exists():
            continue
        frame = load_split_manifest(manifest_dir, split)
        
        if original_filename:
            stem = Path(original_filename).stem
            matches = frame[frame["image_id"].astype(str) == stem]
            if not matches.empty:
                return matches.iloc[0].to_dict()

        matches = frame[frame["image_path"].astype(str) == resolved_image_path]
        if not matches.empty:
            return matches.iloc[0].to_dict()
    return None


def prepare_command(args):
    from bone_age.data import DatasetPaths
    from bone_age.data import write_manifests
    from bone_age.mongodb import resolve_mongo_settings
    from bone_age.mongodb import sync_manifests_to_mongodb

    dataset_paths = DatasetPaths(
        dataset_dir=Path(args.dataset_dir),
        manifest_dir=Path(args.manifest_dir),
    )
    outputs = write_manifests(dataset_paths)
    print("Prepared dataset manifests:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")

    mongo_settings = resolve_mongo_settings(args)
    if mongo_settings:
        counts = sync_manifests_to_mongodb(dataset_paths.manifest_dir, mongo_settings)
        print(
            "Synced manifests to MongoDB:"
            f" database={mongo_settings.database}"
            f" collections={mongo_settings.collection_prefix}_manifests/"
            f"{mongo_settings.collection_prefix}_summaries"
        )
        for split_name, row_count in counts.items():
            print(f"  {split_name}: {row_count} records")


def train_command(args):
    _configure_tensorflow_runtime()
    _report_tensorflow_devices()
    import pandas as pd
    import tensorflow as tf
    from bone_age.modeling import build_model
    from bone_age.modeling import compile_model
    from bone_age.modeling import dataframe_to_dataset
    from bone_age.modeling import model_input_size
    from bone_age.modeling import preprocessing_config_for_model
    from bone_age.modeling import set_backbone_trainable
    from bone_age.mongodb import resolve_mongo_settings
    from bone_age.mongodb import save_training_run_to_mongodb

    manifest_dir = Path(args.manifest_dir)
    mongo_settings = resolve_mongo_settings(args)

    if not mongo_settings and not (manifest_dir / "training.csv").exists():
        prepare_command(args)

    if mongo_settings:
        try:
            train_df = _load_manifest_frame(manifest_dir, "training", mongo_settings)
            val_df = _load_manifest_frame(manifest_dir, "validation", mongo_settings)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "MongoDB is configured, but the required manifest records are missing. "
                "Run the prepare command with the same MongoDB settings first."
            ) from exc
    else:
        try:
            train_df = _load_manifest_frame(manifest_dir, "training", mongo_settings)
            val_df = _load_manifest_frame(manifest_dir, "validation", mongo_settings)
        except FileNotFoundError:
            prepare_command(args)
            train_df = _load_manifest_frame(manifest_dir, "training", mongo_settings)
            val_df = _load_manifest_frame(manifest_dir, "validation", mongo_settings)

    limit = getattr(args, "limit", 0)
    batch_size = getattr(args, "batch_size", 16)
    head_learning_rate = getattr(args, "learning_rate", 3e-4)
    fine_tune_learning_rate = getattr(args, "fine_tune_learning_rate", 1e-5)
    epochs = getattr(args, "epochs", 20)
    freeze_backbone_epochs = max(0, getattr(args, "freeze_backbone_epochs", 5))
    weights_source = getattr(args, "weights_source", "imagenet")
    sex_loss_weight = getattr(args, "sex_loss_weight", 0.05)
    boneage_loss_weight = getattr(args, "boneage_loss_weight", 1.0)
    enable_augmentation = not getattr(args, "disable_augmentation", False)
    resume_from = getattr(args, "resume_from", "")

    if limit:
        train_df = train_df.head(limit).copy()
        val_df = val_df.head(min(limit, len(val_df))).copy()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = MODEL_DIR / "training_log.csv"
    history_frames = []
    completed_epochs = 0

    # If a smoke-test limit is provided, isolate all artifacts into a test folder
    test_mode = bool(limit)
    if test_mode:
        test_artifacts = MODEL_DIR / "test-artifacts"
        test_artifacts.mkdir(parents=True, exist_ok=True)
        checkpoint_dir = test_artifacts
        final_model_path = test_artifacts / "smoke_model.keras"
        csv_path = test_artifacts / "training_log.csv"
        tb_log_dir = test_artifacts / "tensorboard"
        tb_log_dir.mkdir(parents=True, exist_ok=True)
    else:
        checkpoint_dir = CHECKPOINT_DIR
        final_model_path = MODEL_DIR / "bone_age_model.keras"
        tb_log_dir = MODEL_DIR / "tensorboard"

    # Backup existing production EfficientNetV2S checkpoints before any modifications
    try:
        import time
        prod_backup_dir = CHECKPOINT_DIR / "pre-resume-fix"
        prod_backup_dir.mkdir(parents=True, exist_ok=True)
        to_backup = [
            CHECKPOINT_DIR / "latest_model.keras",
            CHECKPOINT_DIR / "latest_model.json",
            CHECKPOINT_DIR / "latest_model.keras.metadata.json",
            CHECKPOINT_DIR / "best_model.keras",
            CHECKPOINT_DIR / "best_model.json",
            MODEL_DIR / "bone_age_model.keras",
            CHECKPOINT_DIR / "latest_model_efficientnetv2s.keras",
            CHECKPOINT_DIR / "latest_model_efficientnetv2s.json",
            CHECKPOINT_DIR / "latest_model_efficientnetv2s.keras.metadata.json",
            CHECKPOINT_DIR / "best_model_efficientnetv2s.keras",
            CHECKPOINT_DIR / "best_model_efficientnetv2s.json",
            MODEL_DIR / "bone_age_model_efficientnetv2s.keras",
        ]
        import shutil
        for p in to_backup:
            if p.exists():
                dest = prod_backup_dir / p.name
                if not dest.exists():
                    shutil.copy2(p, dest)
    except Exception:
        pass

    if resume_from:
        resume_path = Path(resume_from)
        saved_meta = _read_checkpoint_metadata(resume_path)

        # Try to load compiled model (with optimizer) when possible; fall back to uncompiled load.
        try:
            model = tf.keras.models.load_model(resume_from)
        except Exception:
            model = tf.keras.models.load_model(resume_from, compile=False)

        _ensure_multitask_model(model)
        input_size = model_input_size(model)
        preprocessing_config = preprocessing_config_for_model(model)
        train_ds = dataframe_to_dataset(
            train_df,
            batch_size=batch_size,
            training=True,
            image_size=input_size,
            preprocessing_config=preprocessing_config,
        )
        val_ds = dataframe_to_dataset(
            val_df,
            batch_size=batch_size,
            training=False,
            image_size=input_size,
            preprocessing_config=preprocessing_config,
        )

        # Determine completed epochs saved in checkpoint metadata (total epochs completed so far)
        saved_completed = int(saved_meta.get("completed_epochs", 0)) if saved_meta.get("completed_epochs") is not None else 0
        completed_epochs = saved_completed

        # Epoch semantics: --epochs N means total target epochs. When resuming, we continue
        # from saved_completed up to N. Log this to the user.
        print(f"Resuming from epoch {completed_epochs}")
        print(f"Target total epochs: {epochs}")

        # Decide whether backbone should be trainable at resume time.
        # If completed_epochs < freeze_backbone_epochs -> we are still in head warmup (backbone frozen).
        desired_backbone_trainable = completed_epochs >= freeze_backbone_epochs

        # saved_meta may contain backbone_trainable; fall back to inspecting the loaded model.
        saved_backbone_trainable = saved_meta.get("backbone_trainable")
        if saved_backbone_trainable is None:
            try:
                # inspect backbone layer
                b = None
                for layer_name in ("backbone", "efficientnetv2-s", "resnet50"):
                    try:
                        b = model.get_layer(layer_name)
                        break
                    except ValueError:
                        continue
                saved_backbone_trainable = bool(getattr(b, "trainable", False))
            except Exception:
                saved_backbone_trainable = False

        # Decide whether to reuse optimizer or create a fresh one.
        need_new_optimizer = False
        if getattr(model, "optimizer", None) is None:
            need_new_optimizer = True
        else:
            # If metadata indicates different backbone trainable flag, we must replace optimizer.
            if saved_backbone_trainable != desired_backbone_trainable:
                need_new_optimizer = True
            else:
                # Try to verify optimizer variable set matches model.trainable_variables.
                try:
                    opt_var_names = {v.name for v in model.optimizer.weights}
                    model_var_names = {v.name for v in model.trainable_variables}
                    if opt_var_names != model_var_names:
                        need_new_optimizer = True
                except Exception:
                    need_new_optimizer = True

        # If we need a fresh optimizer, set backbone trainable as desired then compile.
        if need_new_optimizer:
            set_backbone_trainable(model, trainable=desired_backbone_trainable)
            lr = head_learning_rate if not desired_backbone_trainable else fine_tune_learning_rate
            compile_model(
                model,
                learning_rate=lr,
                boneage_loss_weight=boneage_loss_weight,
                sex_loss_weight=sex_loss_weight,
            )
            print("Created a new optimizer for the current trainable variable set.")
        else:
            # Reuse optimizer from checkpoint but ensure learning rate is updated to the appropriate phase.
            lr = head_learning_rate if not desired_backbone_trainable else fine_tune_learning_rate
            try:
                model.optimizer.learning_rate.assign(lr)
            except Exception:
                try:
                    model.optimizer.learning_rate = lr
                except Exception:
                    # If we cannot assign, fall back to compiling a fresh optimizer.
                    set_backbone_trainable(model, trainable=desired_backbone_trainable)
                    compile_model(
                        model,
                        learning_rate=lr,
                        boneage_loss_weight=boneage_loss_weight,
                        sex_loss_weight=sex_loss_weight,
                    )
                    print("Couldn't adjust restored optimizer learning rate; created a new optimizer instead.")

        # Fit for the remaining epochs (epochs is total target)
        remaining = max(0, epochs - completed_epochs)
        if remaining > 0:
            callbacks = _build_training_callbacks(csv_path, checkpoint_dir=checkpoint_dir, tb_log_dir=tb_log_dir)
            for cb in callbacks:
                setattr(cb, "_start_epoch_offset", completed_epochs)
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                initial_epoch=completed_epochs,
                epochs=epochs,
                callbacks=callbacks,
                verbose=1,
            )
            stage_name = "resume_full_fine_tune" if desired_backbone_trainable else "resume_head_warmup"
            history_frames.append(_history_frame(history, stage_name, completed_epochs))
    else:
        model = build_model(
            learning_rate=head_learning_rate,
            backbone_trainable=False,
            weights_source=weights_source,
            boneage_loss_weight=boneage_loss_weight,
            sex_loss_weight=sex_loss_weight,
            enable_augmentation=enable_augmentation,
        )
        input_size = model_input_size(model)
        preprocessing_config = preprocessing_config_for_model(model)
        train_ds = dataframe_to_dataset(
            train_df,
            batch_size=batch_size,
            training=True,
            image_size=input_size,
            preprocessing_config=preprocessing_config,
        )
        val_ds = dataframe_to_dataset(
            val_df,
            batch_size=batch_size,
            training=False,
            image_size=input_size,
            preprocessing_config=preprocessing_config,
        )

        stage1_epochs = min(freeze_backbone_epochs, epochs)
        stage2_epochs = max(0, epochs - stage1_epochs)

        if stage1_epochs:
            callbacks = _build_training_callbacks(csv_path, checkpoint_dir=checkpoint_dir, tb_log_dir=tb_log_dir)
            for cb in callbacks:
                setattr(cb, "_start_epoch_offset", completed_epochs)
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=stage1_epochs,
                callbacks=callbacks,
                verbose=1,
            )
            history_frames.append(_history_frame(history, "head_warmup", completed_epochs))
            completed_epochs += stage1_epochs

        if stage2_epochs:
            set_backbone_trainable(model, trainable=True)
            compile_model(
                model,
                learning_rate=fine_tune_learning_rate,
                boneage_loss_weight=boneage_loss_weight,
                sex_loss_weight=sex_loss_weight,
            )
            callbacks = _build_training_callbacks(csv_path, checkpoint_dir=checkpoint_dir, tb_log_dir=tb_log_dir)
            for cb in callbacks:
                setattr(cb, "_start_epoch_offset", completed_epochs)
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                initial_epoch=completed_epochs,
                epochs=completed_epochs + stage2_epochs,
                callbacks=callbacks,
                verbose=1,
            )
            history_frames.append(_history_frame(history, "full_fine_tune", completed_epochs))
    # Save final model to the chosen final_model_path (respecting test mode)
    model.save(final_model_path)
    print(f"Saved final model to {final_model_path}")
    # Write canonical metadata for the final model
    try:
        backbone_name = None
        backbone_trainable = None
        for candidate in ("efficientnetv2-s", "resnet50", "backbone"):
            try:
                layer = model.get_layer(candidate)
                backbone_name = candidate
                backbone_trainable = bool(getattr(layer, "trainable", False))
                break
            except Exception:
                continue
        names = [v.name.rsplit(":", 1)[0] for v in model.trainable_variables]
        meta = {
            "backbone_name": backbone_name,
            "backbone_trainable": backbone_trainable,
            "completed_epochs": int(epochs),
            "learning_rate": float(getattr(getattr(model, "optimizer", None), "learning_rate", float(head_learning_rate) if head_learning_rate is not None else 0.0)),
            "training_stage": ("full_fine_tune" if backbone_trainable else "head_warmup"),
            "trainable_variable_count": len(names),
            "trainable_variable_names": names,
            "timestamp": time.time(),
        }
        (final_model_path.with_suffix(".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if str(final_model_path).endswith(".keras"):
            (final_model_path.with_suffix(final_model_path.suffix + ".metadata.json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except Exception:
        pass

    metrics = model.evaluate(val_ds, verbose=0, return_dict=True)
    # Write validation metrics into the artifact root so smoke tests never touch production
    artifact_root = test_artifacts if test_mode else MODEL_DIR
    metrics_path = artifact_root / "validation_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Validation metrics: {metrics}")
    print(f"Saved validation metrics to {metrics_path}")

    history_frame = pd.concat(history_frames, ignore_index=True) if history_frames else pd.DataFrame()
    history_path = artifact_root / "history.csv"
    history_frame.to_csv(history_path, index=False)
    print(f"Saved history to {history_path}")

    if mongo_settings:
        run_id = save_training_run_to_mongodb(
            mongo_settings,
            args=args,
            final_model_path=final_model_path,
            metrics=metrics,
            history_frame=history_frame,
        )
        print(
            "Saved training run to MongoDB:"
            f" database={mongo_settings.database}"
            f" collection={mongo_settings.collection_prefix}_training_runs"
            f" id={run_id}"
        )


def evaluate_command(args):
    _configure_tensorflow_runtime()
    import tensorflow as tf
    from bone_age.modeling import dataframe_to_dataset
    from bone_age.modeling import model_input_size
    from bone_age.modeling import preprocessing_config_for_model
    from bone_age.mongodb import resolve_mongo_settings
    from bone_age.mongodb import save_evaluation_to_mongodb

    manifest_dir = Path(args.manifest_dir)
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    mongo_settings = resolve_mongo_settings(args)
    if mongo_settings:
        try:
            df = _load_manifest_frame(manifest_dir, args.split, mongo_settings)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "MongoDB is configured, but the required manifest records are missing. "
                "Run the prepare command with the same MongoDB settings first."
            ) from exc
    else:
        try:
            df = _load_manifest_frame(manifest_dir, args.split, mongo_settings)
        except FileNotFoundError:
            prepare_command(args)
            df = _load_manifest_frame(manifest_dir, args.split, mongo_settings)
    df = df.dropna(subset=["boneage_months"]).copy()
    if df.empty:
        raise ValueError(
            f"The '{args.split}' split does not contain labeled bone age values."
        )
    if args.limit:
        df = df.head(args.limit).copy()

    model = tf.keras.models.load_model(model_path)
    _ensure_multitask_model(model)
    ds = dataframe_to_dataset(
        df,
        batch_size=args.batch_size,
        training=False,
        image_size=model_input_size(model),
        preprocessing_config=preprocessing_config_for_model(model),
    )
    metrics = model.evaluate(ds, verbose=1, return_dict=True)
    artifact_root = MODEL_DIR / "test-artifacts" if args.limit else MODEL_DIR
    diagnostics = _save_evaluation_artifacts(model, ds, model_path, args.split, artifact_root=artifact_root)
    metrics["diagnostics"] = diagnostics
    print(json.dumps(metrics, indent=2))

    if mongo_settings:
        evaluation_id = save_evaluation_to_mongodb(
            mongo_settings,
            split=args.split,
            model_path=model_path,
            metrics=metrics,
            batch_size=args.batch_size,
            limit=args.limit,
        )
        print(
            "Saved evaluation to MongoDB:"
            f" database={mongo_settings.database}"
            f" collection={mongo_settings.collection_prefix}_evaluations"
            f" id={evaluation_id}"
        )


def assess_command(args):
    from bone_age.service import assess_image
    from bone_age.mongodb import resolve_mongo_settings
    from bone_age.mongodb import save_assessment_to_mongodb

    model_path = Path(args.model_path)
    image_path = Path(args.image_path)
    manifest_dir = Path(args.manifest_dir)
    mongo_settings = resolve_mongo_settings(args)

    assessment = assess_image(
        image_path,
        model_path=model_path,
        manifest_dir=manifest_dir,
        compare_actual=args.compare_actual,
        mongo_settings=mongo_settings,
    )

    print(json.dumps(assessment, indent=2))

    if mongo_settings:
        assessment_id = save_assessment_to_mongodb(
            mongo_settings,
            assessment,
        )
        print(
            "Saved assessment to MongoDB:"
            f" database={mongo_settings.database}"
            f" collection={mongo_settings.collection_prefix}_assessments"
            f" id={assessment_id}"
        )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Bone age assessment pipeline for the RSNA dataset."
    )
    parser.set_defaults(func=train_command)
    parser.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_DATASET_DIR),
        help="Path to the root of the rsna-bone-age dataset.",
    )
    parser.add_argument(
        "--manifest-dir",
        default=str(DEFAULT_MANIFEST_DIR),
        help="Path where generated CSV manifests should be stored.",
    )
    parser.add_argument(
        "--mongodb-uri",
        default="",
        help="Optional MongoDB connection URI. Can also be set with MONGODB_URI.",
    )
    parser.add_argument(
        "--mongodb-database",
        default="",
        help="Optional MongoDB database name. Can also be set with MONGODB_DATABASE.",
    )
    parser.add_argument(
        "--mongodb-collection-prefix",
        default="bone_age",
        help=(
            "Collection prefix for MongoDB persistence. Can also be set with "
            "MONGODB_COLLECTION_PREFIX."
        ),
    )

    subparsers = parser.add_subparsers(dest="command")

    prepare_parser = subparsers.add_parser(
        "prepare", help="Generate CSV manifests from the RSNA annotation JSON files."
    )
    prepare_parser.set_defaults(func=prepare_command)

    train_parser = subparsers.add_parser(
        "train", help="Train the bone age model on the training split."
    )
    train_parser.set_defaults(func=train_command)
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--batch-size", type=int, default=8)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    train_parser.add_argument("--freeze-backbone-epochs", type=int, default=5)
    train_parser.add_argument(
        "--weights-source",
        choices=["none", "imagenet"],
        default="imagenet",
        help="Defaults to 'imagenet' and falls back to random weights if unavailable.",
    )
    train_parser.add_argument(
        "--resume-from",
        default="",
        help="Resume or fine-tune from a saved multitask .keras model.",
    )
    train_parser.add_argument(
        "--sex-loss-weight",
        type=float,
        default=0.05,
        help="Weight for the auxiliary sex classification objective.",
    )
    train_parser.add_argument(
        "--boneage-loss-weight",
        type=float,
        default=1.0,
        help="Weight for the primary bone age assessment objective.",
    )
    train_parser.add_argument(
        "--disable-augmentation",
        action="store_true",
        help="Disable training-time image augmentation.",
    )
    train_parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional row limit for smoke tests.",
    )

    eval_parser = subparsers.add_parser(
        "evaluate", help="Evaluate a saved model against a prepared split manifest."
    )
    eval_parser.set_defaults(func=evaluate_command)
    eval_parser.add_argument(
        "--split",
        choices=["training", "validation", "test"],
        default="validation",
    )
    eval_parser.add_argument(
        "--model-path",
        default=str(MODEL_DIR / "bone_age_model.keras"),
    )
    eval_parser.add_argument("--batch-size", type=int, default=16)
    eval_parser.add_argument("--limit", type=int, default=0)

    assess_parser = subparsers.add_parser(
        "assess", help="Assess bone age for a single X-ray image."
    )
    assess_parser.set_defaults(func=assess_command)
    assess_parser.add_argument("--image-path", required=True)
    assess_parser.add_argument(
        "--model-path",
        default=str(MODEL_DIR / "bone_age_model.keras"),
    )
    assess_parser.add_argument(
        "--compare-actual",
        action="store_true",
        help="Compare the prediction against the labeled ground truth for the same image.",
    )

    serve_parser = subparsers.add_parser(
        "serve", help="Start a lightweight HTTP API for frontend assessment requests."
    )
    serve_parser.set_defaults(func=lambda args: __import__("bone_age.api", fromlist=["serve_command"]).serve_command(args))
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host address to bind the API server to.",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind the API server to.",
    )
    serve_parser.add_argument(
        "--model-path",
        default=str(MODEL_DIR / "bone_age_model.keras"),
        help="Saved multitask model to use for assessment requests.",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
