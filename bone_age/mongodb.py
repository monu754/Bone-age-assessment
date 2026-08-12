from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import math
import os
from pathlib import Path
from typing import Any


DEFAULT_COLLECTION_PREFIX = "bone_age"


@dataclass(frozen=True)
class MongoSettings:
    uri: str
    database: str
    collection_prefix: str = DEFAULT_COLLECTION_PREFIX

    @property
    def enabled(self) -> bool:
        return bool(self.uri and self.database)


def resolve_mongo_settings(args) -> MongoSettings | None:
    uri = getattr(args, "mongodb_uri", "") or os.getenv("MONGODB_URI", "")
    database = getattr(args, "mongodb_database", "") or os.getenv(
        "MONGODB_DATABASE", ""
    )
    collection_prefix = (
        getattr(args, "mongodb_collection_prefix", "") or os.getenv(
            "MONGODB_COLLECTION_PREFIX", DEFAULT_COLLECTION_PREFIX
        )
    )

    if not uri and not database:
        return None
    if not uri or not database:
        raise ValueError(
            "MongoDB configuration is incomplete. Set both MONGODB_URI and "
            "MONGODB_DATABASE, or pass --mongodb-uri and --mongodb-database."
        )

    return MongoSettings(
        uri=uri,
        database=database,
        collection_prefix=collection_prefix,
    )


def _utc_timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _get_database(settings: MongoSettings):
    try:
        from pymongo import MongoClient
    except ImportError as exc:
        raise ImportError(
            "pymongo is required for MongoDB support. Install the dependencies with "
            "'pip install -r requirements.txt'."
        ) from exc

    client = MongoClient(settings.uri, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")
    return client[settings.database]


def _collection_name(settings: MongoSettings, suffix: str) -> str:
    return f"{settings.collection_prefix}_{suffix}"


def _normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, Path):
            normalized[key] = str(value.resolve())
        elif value is None:
            normalized[key] = None
        elif isinstance(value, float) and math.isnan(value):
            normalized[key] = None
        else:
            normalized[key] = value
    return normalized


def sync_manifests_to_mongodb(
    manifest_dir: Path,
    settings: MongoSettings,
) -> dict[str, int]:
    import pandas as pd
    from pymongo import ReplaceOne

    database = _get_database(settings)
    manifest_collection = database[_collection_name(settings, "manifests")]
    summary_collection = database[_collection_name(settings, "summaries")]

    counts: dict[str, int] = {}

    for split_manifest_path in sorted(manifest_dir.glob("*.csv")):
        if split_manifest_path.stem in {"summary", "rsna_bone_age_all", "test_unlabeled"}:
            continue

        frame = pd.read_csv(split_manifest_path)
        operations = []
        ingested_at = _utc_timestamp()
        for record in frame.to_dict(orient="records"):
            document = _normalize_record(record)
            document["manifest_file"] = split_manifest_path.name
            document["ingested_at"] = ingested_at
            operations.append(
                ReplaceOne(
                    {
                        "split": document["split"],
                        "image_id": str(document["image_id"]),
                    },
                    document,
                    upsert=True,
                )
            )

        if operations:
            manifest_collection.bulk_write(operations, ordered=False)
        counts[split_manifest_path.stem] = len(frame)

    summary_path = manifest_dir / "summary.csv"
    if summary_path.exists():
        summary_frame = pd.read_csv(summary_path)
        ingested_at = _utc_timestamp()
        summary_ops = []
        for record in summary_frame.to_dict(orient="records"):
            document = _normalize_record(record)
            document["summary_file"] = summary_path.name
            document["ingested_at"] = ingested_at
            summary_ops.append(
                ReplaceOne(
                    {"split": document["split"]},
                    document,
                    upsert=True,
                )
            )
        if summary_ops:
            summary_collection.bulk_write(summary_ops, ordered=False)

    return counts


def load_split_manifest_from_mongodb(
    settings: MongoSettings,
    split: str,
):
    import pandas as pd

    database = _get_database(settings)
    collection = database[_collection_name(settings, "manifests")]
    records = list(
        collection.find(
            {"split": split},
            {"_id": 0},
        )
    )
    if not records:
        raise FileNotFoundError(
            f"MongoDB does not contain manifest records for split '{split}'."
        )

    frame = pd.DataFrame(records)
    if "image_id" in frame.columns:
        frame["image_id"] = frame["image_id"].astype(str)
    return frame.sort_values(["split", "image_id"]).reset_index(drop=True)


def find_manifest_record_for_image(
    settings: MongoSettings,
    image_path: Path,
    original_filename: str | None = None,
) -> dict[str, Any] | None:
    database = _get_database(settings)
    collection = database[_collection_name(settings, "manifests")]
    
    if original_filename:
        stem = Path(original_filename).stem
        record = collection.find_one({"image_id": stem}, {"_id": 0})
        if record:
            return record

    record = collection.find_one(
        {"image_path": str(image_path.resolve())},
        {"_id": 0},
    )
    return record


def save_training_run_to_mongodb(
    settings: MongoSettings,
    *,
    args: Any,
    final_model_path: Path,
    metrics: dict[str, Any],
    history_frame: Any,
) -> str:
    database = _get_database(settings)
    collection = database[_collection_name(settings, "training_runs")]
    document = {
        "created_at": _utc_timestamp(),
        "final_model_path": str(final_model_path.resolve()),
        "metrics": metrics,
        "history": history_frame.to_dict(orient="records"),
        "arguments": {
            "epochs": getattr(args, "epochs", None),
            "batch_size": getattr(args, "batch_size", None),
            "learning_rate": getattr(args, "learning_rate", None),
            "fine_tune_learning_rate": getattr(args, "fine_tune_learning_rate", None),
            "freeze_backbone_epochs": getattr(args, "freeze_backbone_epochs", None),
            "weights_source": getattr(args, "weights_source", None),
            "resume_from": getattr(args, "resume_from", None),
            "sex_loss_weight": getattr(args, "sex_loss_weight", None),
            "boneage_loss_weight": getattr(args, "boneage_loss_weight", None),
            "disable_augmentation": getattr(args, "disable_augmentation", None),
            "limit": getattr(args, "limit", None),
        },
    }
    inserted = collection.insert_one(document)
    return str(inserted.inserted_id)


def save_evaluation_to_mongodb(
    settings: MongoSettings,
    *,
    split: str,
    model_path: Path,
    metrics: dict[str, Any],
    batch_size: int,
    limit: int,
) -> str:
    database = _get_database(settings)
    collection = database[_collection_name(settings, "evaluations")]
    inserted = collection.insert_one(
        {
            "created_at": _utc_timestamp(),
            "split": split,
            "model_path": str(model_path.resolve()),
            "batch_size": batch_size,
            "limit": limit,
            "metrics": metrics,
        }
    )
    return str(inserted.inserted_id)


def save_assessment_to_mongodb(
    settings: MongoSettings,
    assessment: dict[str, Any],
) -> str:
    database = _get_database(settings)
    collection = database[_collection_name(settings, "assessments")]
    document = dict(assessment)
    document.setdefault("created_at", _utc_timestamp())
    inserted = collection.insert_one(document)
    return str(inserted.inserted_id)


def get_recent_assessments_from_mongodb(
    settings: MongoSettings,
    limit: int = 50,
) -> list[dict[str, Any]]:
    database = _get_database(settings)
    collection = database[_collection_name(settings, "assessments")]
    cursor = collection.find({}, {"_id": 0}).sort("created_at", -1).limit(limit)
    return list(cursor)

def get_dashboard_metrics_from_mongodb(settings: MongoSettings) -> dict[str, Any]:
    database = _get_database(settings)
    
    # Get latest evaluation
    eval_coll = database[_collection_name(settings, "evaluations")]
    latest_eval = eval_coll.find_one({}, sort=[("created_at", -1)], projection={"_id": 0})
    
    # Get total manifests count
    manifest_coll = database[_collection_name(settings, "manifests")]
    total_labeled = manifest_coll.count_documents({})
    
    # Get latest training run for fine-tune date
    train_coll = database[_collection_name(settings, "training_runs")]
    latest_train = train_coll.find_one({}, sort=[("created_at", -1)], projection={"_id": 0, "created_at": 1})
    
    return {
        "latest_evaluation": latest_eval,
        "latest_training": latest_train,
        "total_labeled_studies": total_labeled
    }
