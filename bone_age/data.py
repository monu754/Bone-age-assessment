from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT_DIR / "rsna-bone-age"
DEFAULT_MANIFEST_DIR = ROOT_DIR / "data" / "manifests"
EXPECTED_SPLITS = ("training", "validation", "test")


@dataclass(frozen=True)
class DatasetPaths:
    dataset_dir: Path = DEFAULT_DATASET_DIR
    manifest_dir: Path = DEFAULT_MANIFEST_DIR


def _numeric_tag_value(tag: dict) -> float | None:
    """Return a finite numeric tag value, ignoring labels such as sex (value=null)."""
    value = tag.get("value")
    if isinstance(value, bool) or value is None:
        return None
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return None
    return numeric_value if numeric_value >= 0 else None


def _extract_boneage_months(tags: list[dict]) -> float | None:
    """Read bone age from the annotation value field, in months.

    Prefer the explicit ``boneage`` tag.  If a source annotation uses a
    different tag name, its only numeric ``value`` is treated as bone age.
    """
    for tag in tags:
        if tag.get("name") == "boneage":
            return _numeric_tag_value(tag)

    numeric_values = [
        value for tag in tags if (value := _numeric_tag_value(tag)) is not None
    ]
    if len(numeric_values) == 1:
        return numeric_values[0]
    return None


def _extract_sex(tags: list[dict]) -> str:
    tag_names = {tag.get("name") for tag in tags}
    if "male" in tag_names and "female" in tag_names:
        raise ValueError("Annotation contains both male and female tags.")
    if "male" in tag_names:
        return "male"
    if "female" in tag_names:
        return "female"
    return "unknown"


def build_manifest(dataset_dir: Path):
    import pandas as pd

    dataset_dir = dataset_dir.resolve()
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    rows: list[dict] = []

    for split in EXPECTED_SPLITS:
        image_dir = dataset_dir / split / "img"
        ann_dir = dataset_dir / split / "ann"

        if not image_dir.exists() or not ann_dir.exists():
            raise FileNotFoundError(
                f"Expected '{split}' to contain both 'img' and 'ann' folders."
            )

        for ann_path in sorted(ann_dir.glob("*.json")):
            with ann_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)

            image_name = ann_path.name.replace(".json", "")
            image_path = image_dir / image_name
            if not image_path.exists():
                raise FileNotFoundError(
                    f"Missing image for annotation '{ann_path.name}': {image_path}"
                )

            tags = payload.get("tags", [])
            boneage = _extract_boneage_months(tags)
            sex = _extract_sex(tags)
            size = payload.get("size", {})

            if boneage is None and split != "test":
                raise ValueError(f"Missing bone age tag in {ann_path}")
            if sex == "unknown":
                raise ValueError(f"Missing sex tag in {ann_path}")

            image_id = image_path.stem
            rows.append(
                {
                    "split": split,
                    "image_id": image_id,
                    "image_path": str(image_path.resolve()),
                    "annotation_path": str(ann_path.resolve()),
                    "boneage_months": boneage,
                    "sex": sex,
                    "sex_code": 1.0 if sex == "male" else 0.0,
                    "height": int(size.get("height", 0)),
                    "width": int(size.get("width", 0)),
                }
            )

    manifest = pd.DataFrame(rows).sort_values(["split", "image_id"]).reset_index(drop=True)
    return manifest


def write_manifests(paths: DatasetPaths) -> dict[str, Path]:
    manifest = build_manifest(paths.dataset_dir)
    paths.manifest_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}
    all_manifest = paths.manifest_dir / "rsna_bone_age_all.csv"
    manifest.to_csv(all_manifest, index=False)
    outputs["all"] = all_manifest

    for split in EXPECTED_SPLITS:
        split_manifest = manifest[manifest["split"] == split].copy()
        split_path = paths.manifest_dir / f"{split}.csv"
        split_manifest.to_csv(split_path, index=False)
        outputs[split] = split_path

    summary = (
        manifest.dropna(subset=["boneage_months"]).groupby("split")
        .agg(
            samples=("image_id", "count"),
            mean_boneage_months=("boneage_months", "mean"),
            male_samples=("sex_code", "sum"),
        )
        .reset_index()
    )
    summary["female_samples"] = summary["samples"] - summary["male_samples"]
    summary_path = paths.manifest_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    outputs["summary"] = summary_path

    unlabeled_test = manifest[manifest["boneage_months"].isna()].copy()
    if not unlabeled_test.empty:
        unlabeled_test_path = paths.manifest_dir / "test_unlabeled.csv"
        unlabeled_test.to_csv(unlabeled_test_path, index=False)
        outputs["test_unlabeled"] = unlabeled_test_path

    return outputs


def load_split_manifest(manifest_dir: Path, split: str):
    import pandas as pd

    manifest_path = manifest_dir / f"{split}.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing manifest for split '{split}'. Run the prepare command first."
        )
    return pd.read_csv(manifest_path)
