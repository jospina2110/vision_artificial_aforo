"""Configuración centralizada y logging estructurado (Cloud Logging)."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    # --- GCP ---
    project_id: str = ""
    firestore_database: str = "(default)"  # ID de la base: "(default)" o una base con nombre (p. ej. db0jorge)
    vertex_location: str = "global"  # Gemini 3.5 no se sirve en us-central1; global o multi-región us/eu
    gemini_model: str = "gemini-3.5-flash"
    public_url: str = ""  # URL de Cloud Run (la usa el bot para enlazar el dashboard)

    # --- Secretos (Secret Manager) ---
    api_key: str = ""  # cámara -> /api/v1/ingest-frame
    dashboard_token: str = ""  # dashboard -> /api/dashboard/*
    telegram_bot_token: str = ""
    telegram_webhook_secret: str = ""
    alert_chat_id: str = ""
    allowed_chat_ids: str = ""

    # --- Zona por defecto (hasta que se edite en el dashboard) ---
    zone_id: str = "principal"
    default_zone_name: str = "Zona principal"
    default_max_capacity: int = 10
    default_alert_threshold_pct: float = 80.0
    default_polygon: str = "80,80;560,80;560,400;80,400"
    frame_width: int = 640
    frame_height: int = 480
    timezone: str = "America/Bogota"

    # --- Visión ---
    model_path: str = "yolo11n.onnx"
    imgsz: int = 640
    conf_threshold: float = 0.35
    iou_threshold: float = 0.5
    onnx_threads: int = 1
    face_blur_fraction: float = 0.35
    zone_anchor: str = "BOTTOM_CENTER"
    # supervision escala lost_track_buffer por frame_rate/30: con 30, el buffer cuenta fotogramas reales.
    track_activation_threshold: float = 0.25
    lost_track_buffer: int = 10
    minimum_matching_threshold: float = 0.7
    tracker_frame_rate: int = 30

    # --- Throttling (cuota gratuita de Firestore: 20 k escrituras/día) ---
    zone_cache_ttl_s: float = 30.0
    state_write_interval_s: float = 15.0
    latest_image_interval_s: float = 60.0
    history_flush_interval_s: float = 60.0
    max_frame_bytes: int = 512_000
    alert_retention_days: int = 30
    history_retention_days: int = 90

    @property
    def authorized_chat_ids(self) -> set[str]:
        ids = {c.strip() for c in self.allowed_chat_ids.split(",") if c.strip()}
        if self.alert_chat_id:
            ids.add(self.alert_chat_id.strip())
        return ids

    def validate_runtime(self) -> None:
        missing = [n for n in ("project_id", "api_key", "dashboard_token", "telegram_bot_token",
                               "telegram_webhook_secret", "alert_chat_id") if not getattr(self, n)]
        if missing:
            raise RuntimeError(f"Faltan variables de configuración: {', '.join(missing)}")


@lru_cache
def get_settings() -> Settings:
    return Settings()


class CloudJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "severity": record.levelname, "message": record.getMessage(), "logger": record.name,
            "time": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(CloudJsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def log_event(logger: logging.Logger, level: int, message: str, **fields) -> None:
    logger.log(level, message, extra={"fields": fields})
