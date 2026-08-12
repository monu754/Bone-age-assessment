from __future__ import annotations

from email.parser import BytesParser
from email.policy import default
from datetime import UTC, datetime
import io
import json
import math
import os
import shutil
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import unquote, urlparse
from uuid import uuid4

from bone_age.mongodb import resolve_mongo_settings, get_recent_assessments_from_mongodb, save_assessment_to_mongodb, get_dashboard_metrics_from_mongodb
from bone_age.service import DEFAULT_MANIFEST_DIR
from bone_age.service import DEFAULT_MODEL_PATH
from bone_age.service import assess_image


ROOT_DIR = Path(__file__).resolve().parents[1]
LOCAL_HISTORY_PATH = ROOT_DIR / "model" / "assessment_history.json"
ASSESSMENT_UPLOAD_DIR = ROOT_DIR / "model" / "assessment_uploads"
GRADCAM_DIR = ROOT_DIR / "model" / "gradcam"
LOCAL_HISTORY_LOCK = Lock()
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def _json_safe(value):
    """Replace non-finite numbers before writing a standards-compliant JSON response."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _coerce_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_multipart_form_data(headers, rfile) -> dict[str, dict[str, str | bytes | None]]:
    content_type = headers.get("Content-Type", "")
    content_length = int(headers.get("Content-Length", "0") or "0")
    if content_length <= 0:
        raise ValueError("Request body is empty.")
    if content_length > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"Upload exceeds the maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )

    body = rfile.read(content_length)
    message = BytesParser(policy=default).parsebytes(
        (
            f"Content-Type: {content_type}\r\n"
            "MIME-Version: 1.0\r\n\r\n"
        ).encode("utf-8")
        + body
    )

    form_data: dict[str, dict[str, str | bytes | None]] = {}
    for part in message.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue

        field_name = part.get_param("name", header="content-disposition")
        if not field_name:
            continue

        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        entry: dict[str, str | bytes | None] = {
            "filename": filename,
            "bytes": payload,
            "value": None,
        }
        if filename is None:
            entry["value"] = payload.decode("utf-8", errors="replace")
        form_data[field_name] = entry

    return form_data


def _utc_timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _load_local_history(limit: int = 50) -> list[dict]:
    with LOCAL_HISTORY_LOCK:
        if not LOCAL_HISTORY_PATH.exists():
            return []

        try:
            payload = json.loads(LOCAL_HISTORY_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []

    if not isinstance(payload, list):
        return []

    records = [item for item in payload if isinstance(item, dict)]
    records.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    return records[:limit]


def _save_local_assessment(assessment: dict) -> None:
    document = dict(assessment)
    document.setdefault("created_at", _utc_timestamp())

    with LOCAL_HISTORY_LOCK:
        existing: list[dict] = []
        if LOCAL_HISTORY_PATH.exists():
            try:
                payload = json.loads(LOCAL_HISTORY_PATH.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = []
            if isinstance(payload, list):
                existing = [item for item in payload if isinstance(item, dict)]

        existing.insert(0, document)
        LOCAL_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOCAL_HISTORY_PATH.write_text(
            json.dumps(existing, indent=2),
            encoding="utf-8",
        )


def _persist_uploaded_image(upload_path: Path, original_filename: str) -> Path:
    safe_name = Path(original_filename or "upload.png").name
    suffix = Path(safe_name).suffix or upload_path.suffix or ".png"
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    stored_name = f"{timestamp}-{uuid4().hex[:8]}{suffix}"
    destination = ASSESSMENT_UPLOAD_DIR / stored_name
    ASSESSMENT_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(upload_path, destination)
    return destination.resolve()


class BoneAgeApiHandler(BaseHTTPRequestHandler):
    server_version = "BoneAgeAPI/1.0"

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(_json_safe(payload), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _send_gradcam_image(self, path: Path) -> None:
        try:
            payload = path.read_bytes()
        except OSError:
            self._send_json({"error": "Grad-CAM image not found."}, status=HTTPStatus.NOT_FOUND)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed_path = urlparse(self.path).path
        if parsed_path.startswith("/api/gradcam/"):
            filename = Path(unquote(parsed_path)).name
            if filename not in {"original.png", "heatmap.png", "overlay.png"}:
                self._send_json({"error": "Grad-CAM image not found."}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_gradcam_image(GRADCAM_DIR / filename)
            return

        if self.path == "/api/health":
            mongo_enabled = bool(
                self.server.mongo_settings and self.server.mongo_settings.enabled
            )
            self._send_json(
                {
                    "status": "ok",
                    "model_path": str(self.server.model_path),
                    "manifest_dir": str(self.server.manifest_dir),
                    "mongo_enabled": mongo_enabled,
                }
            )
            return

        if self.path == "/api/model-info":
            model_path = self.server.model_path
            payload = {
                "model_path": str(model_path),
                "exists": model_path.exists(),
                "supported_formats": ["png", "jpg", "jpeg", "dcm"],
            }
            if model_path.exists():
                payload["size_bytes"] = model_path.stat().st_size
            self._send_json(payload)
            return

        if self.path == "/api/reports":
            try:
                if self.server.mongo_settings and self.server.mongo_settings.enabled:
                    history = get_recent_assessments_from_mongodb(self.server.mongo_settings, limit=1)
                else:
                    history = _load_local_history(limit=1)
                latest = history[0] if history else {}
                report = {
                    "latest_assessment": latest,
                    "summary": {
                        "estimated_bone_age_months": latest.get("assessed_boneage_months"),
                        "predicted_sex": latest.get("assessed_sex"),
                        "confidence_percent": latest.get("assessment_confidence_percent"),
                    },
                }
                self._send_json({"report": report})
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
            
        if self.path == "/api/history":
            try:
                if self.server.mongo_settings and self.server.mongo_settings.enabled:
                    history = get_recent_assessments_from_mongodb(self.server.mongo_settings)
                else:
                    history = _load_local_history()
                self._send_json({"history": history})
            except Exception as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            return

        if self.path == "/api/dashboard":
            if not (self.server.mongo_settings and self.server.mongo_settings.enabled):
                self._send_json(
                    {
                        "dashboard": {
                            "latest_evaluation": None,
                            "latest_training": None,
                            "total_labeled_studies": 0,
                        }
                    }
                )
                return
            try:
                metrics = get_dashboard_metrics_from_mongodb(self.server.mongo_settings)
                self._send_json({"dashboard": metrics})
            except Exception as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path not in {"/api/assess", "/api/predict", "/api/upload"}:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self._send_json(
                {"error": "Expected multipart/form-data upload."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        try:
            form = _parse_multipart_form_data(self.headers, self.rfile)
        except ValueError as exc:
            self._send_json(
                {"error": str(exc)},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        file_field = form.get("file")
        if file_field is None or not file_field.get("bytes"):
            self._send_json(
                {"error": "Request must include a file field named 'file'."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        compare_actual = False
        compare_actual_field = form.get("compareActual")
        if compare_actual_field and compare_actual_field.get("value"):
            compare_actual = _coerce_bool(str(compare_actual_field["value"]))

        filename = Path(str(file_field.get("filename") or "upload.png"))
        suffix = filename.suffix.lower() if filename.suffix else ".png"
        if suffix not in {".png", ".jpg", ".jpeg", ".dcm", ".bmp"}:
            self._send_json({"error": "Unsupported image format."}, status=HTTPStatus.BAD_REQUEST)
            return

        payload = bytes(file_field["bytes"] or b"")
        if len(payload) > MAX_UPLOAD_BYTES:
            self._send_json({"error": "Upload exceeds the maximum size of 20 MB."}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
                temp_path = Path(handle.name)
                handle.write(payload)

            if suffix != ".dcm":
                from PIL import Image
                with Image.open(temp_path) as handle:
                    handle.verify()

            assessment = assess_image(
                temp_path,
                model_path=self.server.model_path,
                manifest_dir=self.server.manifest_dir,
                compare_actual=compare_actual,
                mongo_settings=self.server.mongo_settings,
                original_filename=filename.name,
            )
            gradcam = assessment.get("gradcam")
            if isinstance(gradcam, dict):
                gradcam["original_url"] = "/api/gradcam/original.png"
                gradcam["heatmap_url"] = "/api/gradcam/heatmap.png"
                gradcam["overlay_url"] = "/api/gradcam/overlay.png"
            persisted_upload_path = _persist_uploaded_image(temp_path, filename.name)
            assessment["image_path"] = str(persisted_upload_path)
            assessment["uploaded_image_path"] = str(persisted_upload_path)
            assessment["uploaded_filename"] = filename.name
            assessment.setdefault("created_at", _utc_timestamp())

            if self.server.mongo_settings and self.server.mongo_settings.enabled:
                save_assessment_to_mongodb(self.server.mongo_settings, assessment)
            else:
                _save_local_assessment(assessment)
                
            self._send_json(assessment)
        except Exception as exc:
            self._send_json(
                {"error": str(exc)},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        finally:
            if temp_path and temp_path.exists():
                os.unlink(temp_path)


class BoneAgeApiServer(ThreadingHTTPServer):
    def __init__(self, server_address, RequestHandlerClass, *, model_path: Path, manifest_dir: Path, mongo_settings):
        super().__init__(server_address, RequestHandlerClass)
        self.model_path = model_path
        self.manifest_dir = manifest_dir
        self.mongo_settings = mongo_settings


def serve_command(args) -> None:
    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", 8000)
    model_path = Path(getattr(args, "model_path", DEFAULT_MODEL_PATH)).resolve()
    manifest_dir = Path(getattr(args, "manifest_dir", DEFAULT_MANIFEST_DIR)).resolve()
    mongo_settings = resolve_mongo_settings(args)

    server = BoneAgeApiServer(
        (host, port),
        BoneAgeApiHandler,
        model_path=model_path,
        manifest_dir=manifest_dir,
        mongo_settings=mongo_settings,
    )
    print(f"Serving Bone Age API on http://{host}:{port}")
    print(f"Using model: {model_path}")
    server.serve_forever()
