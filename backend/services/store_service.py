"""Persistencia única en Firestore: zona, estado, imágenes, alertas (con foto) e historial por hora."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Protocol

from google.cloud import firestore

from config import Settings, log_event
from models import AlertEvent, AlertRecord, HourBucket, ZonePolygon, ZoneState

logger = logging.getLogger(__name__)

IMG_ANNOTATED = "latest_annotated"
IMG_CLEAN = "latest_clean"
_ALERT_LIST_FIELDS = ["occurred_at", "zone_name", "count", "max_capacity", "percentage", "tracker_ids"]


class Store(Protocol):
    """Puerto de persistencia (Firestore en producción, memoria en pruebas)."""

    def get_zone(self, zone_id: str) -> ZonePolygon | None: ...
    def save_zone(self, zone: ZonePolygon) -> None: ...
    def get_state(self, zone_id: str) -> ZoneState | None: ...
    def save_state(self, state: ZoneState) -> None: ...
    def save_image(self, name: str, jpeg: bytes, captured_at: datetime) -> None: ...
    def get_image(self, name: str) -> tuple[bytes, datetime] | None: ...
    def add_alert(self, event: AlertEvent, jpeg: bytes) -> str: ...
    def list_alerts(self, limit: int) -> list[AlertRecord]: ...
    def get_alert_photo(self, alert_id: str) -> bytes | None: ...
    def get_bucket(self, key: str) -> HourBucket | None: ...
    def save_bucket(self, bucket: HourBucket) -> None: ...
    def list_buckets(self, since_fecha: str) -> list[HourBucket]: ...


class FirestoreStore:
    def __init__(self, settings: Settings, client: firestore.Client | None = None) -> None:
        self._s = settings
        db = client or firestore.Client(project=settings.project_id, database=settings.firestore_database)
        self._zones = db.collection("zonas")
        self._states = db.collection("estado_zona")
        self._images = db.collection("imagenes")
        self._alerts = db.collection("alertas")
        self._buckets = db.collection("historial_hora")

    # ---- zona / estado ----
    def get_zone(self, zone_id: str) -> ZonePolygon | None:
        snap = self._zones.document(zone_id).get()
        return ZonePolygon.from_document(snap.to_dict()) if snap.exists else None

    def save_zone(self, zone: ZonePolygon) -> None:
        self._zones.document(zone.zone_id).set(zone.to_document())

    def get_state(self, zone_id: str) -> ZoneState | None:
        snap = self._states.document(zone_id).get()
        return ZoneState.model_validate(snap.to_dict()) if snap.exists else None

    def save_state(self, state: ZoneState) -> None:
        self._states.document(state.zone_id).set(state.model_dump(mode="python"))

    # ---- imágenes (JPEG ~30-60 KB < límite de 1 MiB por documento) ----
    def save_image(self, name: str, jpeg: bytes, captured_at: datetime) -> None:
        self._images.document(name).set({"jpeg": jpeg, "captured_at": captured_at})

    def get_image(self, name: str) -> tuple[bytes, datetime] | None:
        snap = self._images.document(name).get()
        if not snap.exists:
            return None
        data = snap.to_dict()
        return bytes(data["jpeg"]), data["captured_at"]

    # ---- alertas con foto (TTL por campo expira_en) ----
    def add_alert(self, event: AlertEvent, jpeg: bytes) -> str:
        ref = self._alerts.document()
        doc = event.model_dump(mode="python", exclude={"event_type", "alert_id"})
        doc.update(jpeg=jpeg, expira_en=event.occurred_at + timedelta(days=self._s.alert_retention_days))
        ref.set(doc)
        log_event(logger, logging.INFO, "alerta guardada", alert_id=ref.id, bytes=len(jpeg))
        return ref.id

    def list_alerts(self, limit: int) -> list[AlertRecord]:
        query = (self._alerts.order_by("occurred_at", direction=firestore.Query.DESCENDING)
                 .limit(limit).select(_ALERT_LIST_FIELDS))
        return [AlertRecord(id=d.id, **d.to_dict()) for d in query.stream()]

    def get_alert_photo(self, alert_id: str) -> bytes | None:
        snap = self._alerts.document(alert_id).get()
        return bytes(snap.to_dict()["jpeg"]) if snap.exists else None

    # ---- historial por hora (TTL por campo expira_en) ----
    def get_bucket(self, key: str) -> HourBucket | None:
        snap = self._buckets.document(key).get()
        return HourBucket.model_validate(snap.to_dict()) if snap.exists else None

    def save_bucket(self, bucket: HourBucket) -> None:
        self._buckets.document(bucket.key).set(bucket.model_dump(mode="python"))

    def list_buckets(self, since_fecha: str) -> list[HourBucket]:
        docs = self._buckets.where("fecha", ">=", since_fecha).stream()
        return sorted((HourBucket.model_validate(d.to_dict()) for d in docs), key=lambda b: (b.fecha, b.hora))


def retention_deadline(at: datetime, days: int) -> datetime:
    return (at if at.tzinfo else at.replace(tzinfo=timezone.utc)) + timedelta(days=days)
