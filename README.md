# Bone Age Assessment on RSNA Hand X-rays

This project trains and runs a bone age assessment pipeline on the local `rsna-bone-age` dataset already present in this workspace. The current codebase uses a multitask deep learning model that predicts:

1. Bone age in months
2. Sex probability (`male` probability)

That means the current model is a multi-output model, even when you run inference on a single image.

## Project goal

The main goal of this repository is to:

- prepare manifest files from the RSNA annotation JSON files
- train a multitask model on the `training` split
- validate it on the `validation` split
- evaluate a saved model on any prepared split
- assess a single X-ray image and return both bone age and sex inference
- persist manifests and model outputs to MongoDB for analytics use cases

## Current project structure

```text
Bone Age Assessment/
|-- bone_age/
|   |-- __init__.py
|   |-- cli.py                 # command-line entrypoints
|   |-- data.py                # dataset parsing and CSV manifest creation
|   |-- mongodb.py             # optional MongoDB persistence layer
|   |-- modeling.py            # TensorFlow model, datasets, losses, metrics
|   `-- runtime.py             # TensorFlow runtime / CPU configuration
|-- data/
|   |-- images/
|   |-- labels.csv
|   `-- manifests/
|       |-- rsna_bone_age_all.csv
|       |-- training.csv
|       |-- validation.csv
|       |-- test.csv
|       |-- test_unlabeled.csv
|       `-- summary.csv
|-- model/
|   |-- checkpoints/
|   |   |-- best_model.keras
|   |   `-- latest_model.keras
|   |-- bone_age_model.keras
|   |-- smoke_multitask_model.keras
|   |-- history.csv
|   |-- training_log.csv
|   `-- validation_metrics.json
|-- notebooks/
|-- rsna-bone-age/
|   |-- training/
|   |-- validation/
|   `-- test/
|-- main.py                    # thin launcher, calls bone_age.cli.main()
|-- requirements.txt
`-- README.md
```

## Core code files and what they do

### `main.py`

- Minimal entrypoint
- Simply calls `bone_age.cli.main()`

### `bone_age/cli.py`

This is the main command-line controller. It provides four commands:

- `prepare`
- `train`
- `evaluate`
- `assess`

It also:

- auto-runs manifest preparation if `training.csv` is missing
- handles callbacks, checkpoints, CSV logs, final model export, and validation metric export
- enforces that loaded models must be the newer multitask architecture with outputs:
  - `boneage_months`
  - `sex_probability`

### `bone_age/data.py`

This file:

- reads the annotation JSON files from `rsna-bone-age/<split>/ann`
- matches them with images from `rsna-bone-age/<split>/img`
- extracts:
  - `boneage`
  - sex tag (`male` / `female`)
  - image width and height
- writes all manifest CSVs into `data/manifests/`

### `bone_age/modeling.py`

This file defines the full TensorFlow/Keras modeling pipeline:

- PNG image decoding
- image resizing to `224 x 224`
- dataset creation with `tf.data`
- model architecture
- optimizer, losses, and metrics
- backbone freezing / unfreezing support

### `bone_age/mongodb.py`

This file:

- resolves MongoDB settings from CLI flags or environment variables
- syncs prepared manifest rows and summaries into MongoDB
- stores training runs, evaluation metrics, and assessment outputs
- keeps MongoDB optional so the file-based workflow still works when no database is configured

### `bone_age/runtime.py`

This configures TensorFlow to run safely on this Windows setup:

- suppresses noisy TensorFlow logs
- disables GPU usage on native Windows
- disables oneDNN optimizations
- forces CPU execution

## Dataset details

The code expects the dataset in this layout:

```text
rsna-bone-age/
|-- training/
|   |-- img/
|   `-- ann/
|-- validation/
|   |-- img/
|   `-- ann/
`-- test/
    |-- img/
    `-- ann/
```

Each annotation contributes these fields to the manifest:

- `split`
- `image_id`
- `image_path`
- `annotation_path`
- `boneage_months`
- `sex`
- `sex_code`
- `height`
- `width`

### Prepared split summary in this workspace

From `data/manifests/summary.csv`:

- `training`: 12,611 labeled samples
- `validation`: 1,425 labeled samples

The prepared `test.csv` is present, but the code treats unlabeled test rows separately and also writes `test_unlabeled.csv`.

## Python environment

The original Windows virtual environments (`.venv` and `.python312pkg`) are not
portable to Linux. On Linux Mint, create and use a Linux-native environment:

```bash
python3 -m venv .venv-linux
./.venv-linux/bin/python -m pip install -r requirements.txt
```

Run project commands with `./.venv-linux/bin/python`, for example:

```bash
./.venv-linux/bin/python main.py prepare
./.venv-linux/bin/python main.py evaluate --split validation
./.venv-linux/bin/python main.py serve
```

The PowerShell examples below are retained only as historical Windows usage;
they are not valid on Linux. Use POSIX paths such as `model/bone_age_model.keras`
and `rsna-bone-age/validation/img/10018.png` instead of backslash paths.

This workspace is using the local Python interpreter:

```powershell
& ".\.python312pkg\tools\python.exe"
```

Install dependencies with:

```powershell
& ".\.python312pkg\tools\python.exe" -m pip install -r requirements.txt
```

### Current dependencies

From `requirements.txt`:

- `tensorflow`
- `pandas`
- `matplotlib`
- `opencv-python`
- `scikit-learn`
- `numpy`
- `pymongo`

## MongoDB support

This codebase now supports MongoDB as an optional persistence layer for Big Data / analytics work.

If MongoDB is configured, the CLI still writes its normal local files and console output, and additionally stores:

- manifest rows in `<prefix>_manifests`
- split summaries in `<prefix>_summaries`
- training runs in `<prefix>_training_runs`
- evaluation metrics in `<prefix>_evaluations`
- single-image predictions in `<prefix>_assessments`

When MongoDB is configured, `train` and `evaluate` use MongoDB as the primary manifest source and do not fall back to CSV files. In that mode, run `prepare` with the same MongoDB settings first.

MongoDB settings can be supplied through either CLI flags or environment variables:

- `--mongodb-uri` or `MONGODB_URI`
- `--mongodb-database` or `MONGODB_DATABASE`
- `--mongodb-collection-prefix` or `MONGODB_COLLECTION_PREFIX`

## Commands available in the codebase

### 1. Prepare dataset manifests

This reads the dataset and generates the CSV files used by training and evaluation.

```powershell
& ".\.python312pkg\tools\python.exe" main.py prepare
```

Prepare manifests and sync them to MongoDB:

```powershell
& ".\.python312pkg\tools\python.exe" main.py --mongodb-uri "mongodb://localhost:27017" --mongodb-database "bone_age_analytics" prepare
```

Generated files:

- `data/manifests/rsna_bone_age_all.csv`
- `data/manifests/training.csv`
- `data/manifests/validation.csv`
- `data/manifests/test.csv`
- `data/manifests/test_unlabeled.csv`
- `data/manifests/summary.csv`

### 2. Train the model

Default training command:

```powershell
& ".\.python312pkg\tools\python.exe" main.py train
```

Useful explicit version:

```powershell
& ".\.python312pkg\tools\python.exe" main.py train --epochs 20 --batch-size 8
```

### 3. Quick smoke training run

This is useful for checking whether the pipeline is working without training on the full dataset.

```powershell
& ".\.python312pkg\tools\python.exe" main.py train --epochs 1 --batch-size 4 --limit 64
```

### 4. Resume or continue training from an existing multitask checkpoint

```powershell
& ".\.python312pkg\tools\python.exe" main.py train --resume-from ".\model\checkpoints\latest_model.keras" --epochs 10 --batch-size 8
```

When `--resume-from` is used:

- the saved model is loaded
- the code checks that it is the multitask architecture
- the backbone is set trainable
- training continues with the fine-tuning learning rate

### 5. Train from scratch without ImageNet initialization

```powershell
& ".\.python312pkg\tools\python.exe" main.py train --weights-source none
```

### 6. Train without augmentation

```powershell
& ".\.python312pkg\tools\python.exe" main.py train --disable-augmentation
```

### 7. Evaluate a saved model

Default validation evaluation:

```powershell
& ".\.python312pkg\tools\python.exe" main.py evaluate --split validation
```

Evaluate on training split:

```powershell
& ".\.python312pkg\tools\python.exe" main.py evaluate --split training
```

Evaluate on a specific model file:

```powershell
& ".\.python312pkg\tools\python.exe" main.py evaluate --split validation --model-path ".\model\bone_age_model.keras"
```

Evaluate and save the metrics to MongoDB:

```powershell
& ".\.python312pkg\tools\python.exe" main.py --mongodb-uri "mongodb://localhost:27017" --mongodb-database "bone_age_analytics" evaluate --split validation --model-path ".\model\bone_age_model.keras"
```

### 8. Assess a single X-ray image

This command is for a single image input, but the output is still multi-output.

```powershell
& ".\.python312pkg\tools\python.exe" main.py assess --model-path ".\model\bone_age_model.keras" --image-path ".\rsna-bone-age\validation\img\10018.png"
```

Returned JSON fields:

- `image_path`
- `model_path`
- `assessed_boneage_months`
- `assessed_sex`
- `assessed_sex_probability_male`

Assess and save the prediction to MongoDB:

```powershell
& ".\.python312pkg\tools\python.exe" main.py --mongodb-uri "mongodb://localhost:27017" --mongodb-database "bone_age_analytics" assess --model-path ".\model\bone_age_model.keras" --image-path ".\rsna-bone-age\validation\img\10018.png"
```

## Full training arguments

The `train` command supports these arguments:

- `--epochs` default: `20`
- `--batch-size` default: `8`
- `--learning-rate` default: `3e-4`
- `--fine-tune-learning-rate` default: `1e-5`
- `--freeze-backbone-epochs` default: `5`
- `--weights-source` choices: `imagenet`, `none`
- `--resume-from` path to an existing multitask `.keras` model
- `--sex-loss-weight` default: `0.05`
- `--boneage-loss-weight` default: `1.0`
- `--disable-augmentation`
- `--limit` optional row limit for smoke tests

## What model is used in this project

The current project uses:

- `ResNet50` as the image backbone
- input image size `384 x 384`
- TensorFlow / Keras Functional API
- a shared feature trunk after the backbone
- two task heads:
  - bone age regression head
  - sex classification head

### Detailed architecture

1. Input layer named `image` with shape `(384, 384, 3)`
2. Optional augmentation block:
   - `RandomRotation(0.08)`
   - `RandomZoom(0.12)`
   - `RandomTranslation(0.08, 0.08)`
   - `RandomContrast(0.12)`
3. EfficientNetV2 preprocessing
4. `EfficientNetV2S(include_top=False, weights="imagenet")`
5. `GlobalAveragePooling2D`
6. `BatchNormalization`
7. `Dropout(0.25)`
8. Shared dense layer: `Dense(512, relu)`
9. Shared `BatchNormalization`
10. Shared `Dropout(0.3)`
11. Bone age head:
    - `Dense(256, relu)`
    - `Dropout(0.2)`
    - `Dense(1, name="boneage_months")`
12. Sex head:
    - `Dense(128, relu)`
    - `Dropout(0.1)`
    - `Dense(1, activation="sigmoid", name="sex_probability")`

### Model outputs

The current model has exactly two outputs:

- `boneage_months`
- `sex_probability`

So:

- this codebase is currently a **multi-output model**
- this codebase does **not** currently provide a separate single-output training command
- older single-output models are considered incompatible by the current code

## Single-output vs multi-output in this codebase

This is important because the repository contains references to older behavior.

### Multi-output model

This is the active and supported approach in the current code.

Outputs:

- bone age prediction
- sex probability prediction

Training command:

```powershell
& ".\.python312pkg\tools\python.exe" main.py train
```

Single-image checking command:

```powershell
& ".\.python312pkg\tools\python.exe" main.py assess --image-path ".\path\to\image.png"
```

### Single-output model

A dedicated single-output model is **not implemented in the current code**.

That means:

- there is no command like "train only bone age without sex output" in the current CLI
- `evaluate` expects the newer multitask model
- `assess` expects the newer multitask model
- older saved architectures are rejected by `_ensure_multitask_model()`

If you want a real single-output training path later, the code would need a separate architecture or a flag that removes the `sex_probability` head.

## Training strategy used by the current code

The repository uses a two-stage training strategy when not resuming from a checkpoint:

### Stage 1: head warmup

- build model with backbone frozen
- train only the upper layers first
- uses `--learning-rate` default `3e-4`
- default duration: first `5` epochs

### Stage 2: full fine-tuning

- unfreeze backbone
- recompile the model
- continue training end-to-end
- uses `--fine-tune-learning-rate` default `5e-5`

If `--epochs` is less than `--freeze-backbone-epochs`, only stage 1 runs.

If `--resume-from` is used, training skips the warmup build path and fine-tunes the loaded multitask model directly.

## Losses, metrics, and optimizer

### Optimizer

- `Adam`

### Loss functions

- `boneage_months`: `Huber(delta=12.0)`
- `sex_probability`: `BinaryCrossentropy(label_smoothing=0.02)`

### Default loss weights

- bone age loss weight: `1.0`
- sex loss weight: `0.05`

### Metrics tracked

For bone age:

- `mae`
- `rmse`

For sex prediction:

- `accuracy`
- `auc`

## Callbacks used during training

Training uses these callbacks:

### Model checkpoints

- `model/checkpoints/best_model.keras`
  - monitored on `val_boneage_months_mae`
  - best only
- `model/checkpoints/latest_model.keras`
  - latest epoch save

### Early stopping

- monitor: `val_boneage_months_mae`
- patience: `4`
- restores best weights

### Learning rate reduction

- monitor: `val_boneage_months_mae`
- factor: `0.5`
- patience: `2`
- minimum LR: `1e-6`

### CSV logging

- `model/training_log.csv`

## Files produced by training

After training, the code writes:

- `model/checkpoints/best_model.keras`
- `model/checkpoints/latest_model.keras`
- `model/bone_age_model.keras`
- `model/training_log.csv`
- `model/history.csv`
- `model/validation_metrics.json`

### Meaning of each output file

- `best_model.keras`: best ResNet50 checkpoint according to validation bone age MAE
- `latest_model.keras`: last saved ResNet50 checkpoint
- `bone_age_model.keras`: final ResNet50 export after training finishes
- `training_log.csv`: raw callback logging from training
- `history.csv`: combined stage-wise history with stage labels such as `head_warmup`, `full_fine_tune`, or `resume_fine_tune`
- `validation_metrics.json`: final validation metrics from `model.evaluate()`

## Current trained model information in this workspace

The saved main model in this workspace is:

- `model/bone_age_model.keras`

Its outputs are:

- `boneage_months`
- `sex_probability`

The retained `model/bone_age_model.keras` is a legacy ResNet50 artifact. New training uses EfficientNetV2S and writes separate filenames; its inference model has 21,224,802 parameters.

## Current validation metrics in this workspace

From `model/validation_metrics.json`:

- validation bone age loss: `104.5174`
- validation bone age MAE: `13.6144`
- validation bone age RMSE: `17.4671`
- overall loss: `104.7350`
- sex accuracy: `0.5930`
- sex AUC: `0.6414`
- sex loss: `0.6708`

## Important behavior notes

### 1. Manifest preparation can happen automatically

If `training.csv` is missing, the training command automatically runs `prepare`.

### 2. Native Windows TensorFlow is CPU-only here

The runtime preserves available GPU visibility, enables on-demand GPU memory growth, and reports the detected device at training startup.

### 3. ImageNet initialization is the default

By default the code tries:

- `EfficientNetV2S(weights="imagenet")`

If pretrained weights are unavailable, it automatically falls back to random initialization.

### 4. Test split handling

The code allows evaluation on `test`, but if bone age labels are missing for that split, evaluation will fail because `evaluate` drops rows without `boneage_months` and requires labeled data.

### 5. Current assess command is single-image input, not single-output model

`assess` accepts one image at a time, but the model still returns multiple outputs internally.

## Recommended command set for this project

If you want the normal full workflow, use these commands in order:

### Prepare manifests

```powershell
& ".\.python312pkg\tools\python.exe" main.py prepare
```

### Train the multitask model

```powershell
& ".\.python312pkg\tools\python.exe" main.py train --epochs 20 --batch-size 8
```

### Evaluate the trained model on validation

```powershell
& ".\.python312pkg\tools\python.exe" main.py evaluate --split validation --model-path ".\model\bone_age_model.keras"
```

### Check a single image

```powershell
& ".\.python312pkg\tools\python.exe" main.py assess --model-path ".\model\bone_age_model.keras" --image-path ".\rsna-bone-age\validation\img\10018.png"
```

## Summary

This repository currently supports one main modeling approach:

- an `EfficientNetV2S`-based multitask model
- primary task: bone age regression
- auxiliary task: sex classification
- optional MongoDB persistence for analytics-ready outputs

There is currently:

- support for full training
- support for resume training
- support for evaluation
- support for single-image assessment
- no dedicated current single-output training pipeline

## React frontend

A dedicated React frontend now lives in `frontend/`.

It presents:

- project overview and validation metrics
- dataset coverage from the current manifest summaries
- model trend visualization from the saved history
- a professional assessment workspace with local image preview

### Run the frontend

From the project root:

```powershell
cd .\frontend
npm install
npm run dev
```

`npm run dev` now starts both the Vite frontend and the local Python inference API together.

### Important note

The frontend now calls the built-in Python HTTP API at `/api/assess` for real model inference. The same project logic is still available directly from the CLI through:

```powershell
& ".\.python312pkg\tools\python.exe" main.py assess --model-path ".\model\bone_age_model.keras" --image-path ".\path\to\image.png"
```

If you want, the next improvement can be adding a separate documented command set for:

- true single-output bone age training only
- batch prediction on a whole folder of images
- export of predictions to CSV
