"""Zona dinámica, histéresis anti-spam y disparo de alertas con foto."""
from __future__ import annotations

import logging
import threading
import time
from enum import Enum
from typing import Protocol
from zoneinfo import ZoneInfo

from config import Settings, log_event
from models import AlertEvent, AlertType, FrameResult, ZonePolygon, ZoneState
from services.store_service import IMG_ANNOTATED, IMG_CLEAN, Store

logger = logging.getLogger(__name__)


class Transition(str, Enum):
    NONE = "none"
    ALERT = "alert"
    NORMALIZED = "normalized"


def compute_percentage(count: int, capacity: int) -> float:
    return round(count / capacity * 100, 1) if capacity > 0 else 0.0


def evaluate_hysteresis(alert_active: bool, percentage: float, high: float, low: float) -> Transition:
    """Alerta al subir a >= high; normalización solo al bajar de < low (banda muerta = sin spam)."""
    if not alert_active and percentage >= high:
        return Transition.ALERT
    if alert_active and percentage < low:
        return Transition.NORMALIZED
    return Transition.NONE


class AlertNotifier(Protocol):
    def send_alert_photo(self, event: AlertEvent, jpeg: bytes) -> None: ...
    def send_normalization(self, event: AlertEvent) -> None: ...


class Recorder(Protocol):
    def record(self, result: FrameResult, local_now, is_alert: bool) -> None: ...


class OccupancyService:
    def __init__(self, settings: Settings, store: Store, notifier: AlertNotifier, history: Recorder,
                 clock=time.monotonic) -> None:
        self._s, self._store, self._notifier, self._history, self._clock = settings, store, notifier, history, clock
        self._tz = ZoneInfo(settings.timezone)
        self._lock = threading.RLock()
        self._zone: ZonePolygon | None = None
        self._zone_loaded_at = float("-inf")
        self._state: ZoneState | None = None
        self._last_state_write = float("-inf")
        self._last_images = float("-inf")

    # ---- zona ----
    def default_zone(self) -> ZonePolygon:
        return ZonePolygon(
            zone_id=self._s.zone_id, name=self._s.default_zone_name,
            points=ZonePolygon.parse_points(self._s.default_polygon), max_capacity=self._s.default_max_capacity,
            alert_threshold_pct=self._s.default_alert_threshold_pct,
            frame_width=self._s.frame_width, frame_height=self._s.frame_height,
        )

    def get_zone(self) -> ZonePolygon:
        with self._lock:
            if self._zone is None or self._clock() - self._zone_loaded_at > self._s.zone_cache_ttl_s:
                try:
                    self._zone = self._store.get_zone(self._s.zone_id) or self._zone or self.default_zone()
                except Exception:  # noqa: BLE001 - se conserva la última zona conocida
                    logger.exception("no se pudo leer la zona")
                    self._zone = self._zone or self.default_zone()
                self._zone_loaded_at = self._clock()
            return self._zone

    def update_zone(self, zone: ZonePolygon) -> None:
        with self._lock:
            self._store.save_zone(zone)
            self._zone, self._zone_loaded_at = zone, self._clock()
        log_event(logger, logging.INFO, "zona actualizada", capacidad=zone.max_capacity,
                  umbral=zone.alert_threshold_pct, puntos=zone.points)

    # ---- estado ----
    def get_state(self) -> ZoneState:
        with self._lock:
            if self._state is None:
                loaded = None
                try:
                    loaded = self._store.get_state(self._s.zone_id)
                except Exception:  # noqa: BLE001
                    logger.exception("no se pudo leer el estado")
                self._state = loaded or ZoneState(zone_id=self._s.zone_id)
            return self._state.model_copy(deep=True)

    def _save_state(self, state: ZoneState, force: bool) -> None:
        now = self._clock()
        if not force and now - self._last_state_write < self._s.state_write_interval_s:
            return
        try:
            self._store.save_state(state)
            self._last_state_write = now
        except Exception:  # noqa: BLE001
            logger.exception("no se pudo guardar el estado")

    # ---- cada fotograma ----
    def handle_result(self, result: FrameResult, zone: ZonePolygon) -> AlertEvent | None:
        with self._lock:
            state = self.get_state()
            self._state = state
            changed = state.current_count != result.count or state.tracker_ids != result.tracker_ids
            transition = evaluate_hysteresis(
                state.alert_active, result.percentage, zone.alert_threshold_pct, zone.normalize_threshold_pct
            )
            event: AlertEvent | None = None

            if transition is Transition.ALERT:
                event = self._event(result, AlertType.ALERT)
                try:
                    self._notifier.send_alert_photo(event, result.annotated_jpeg)
                except Exception:  # noqa: BLE001 - sin éxito no se marca activa: se reintenta en el siguiente fotograma
                    logger.exception("falló el envío de la alerta a Telegram")
                    event = None
                else:
                    state.alert_active, state.last_alert_at = True, result.captured_at
                    try:
                        event.alert_id = state.last_alert_id = self._store.add_alert(event, result.annotated_jpeg)
                    except Exception:  # noqa: BLE001
                        logger.exception("no se pudo guardar la alerta con su foto")
            elif transition is Transition.NORMALIZED:
                event = self._event(result, AlertType.NORMALIZED)
                try:
                    self._notifier.send_normalization(event)
                except Exception:  # noqa: BLE001
                    logger.exception("falló el aviso de normalización")
                    event = None
                else:
                    state.alert_active, state.last_normalized_at = False, result.captured_at

            now = self._clock()
            if event is not None or now - self._last_images >= self._s.latest_image_interval_s:
                self._save_latest_images(result)
                self._last_images = now

            state.current_count, state.tracker_ids = result.count, list(result.tracker_ids)
            state.percentage, state.max_capacity, state.last_frame_at = result.percentage, result.max_capacity, result.captured_at
            self._save_state(state, force=event is not None or changed)

            is_alert = event is not None and event.event_type is AlertType.ALERT
            try:
                self._history.record(result, result.captured_at.astimezone(self._tz), is_alert)
            except Exception:  # noqa: BLE001
                logger.exception("no se pudo registrar el historial")
            if event:
                log_event(logger, logging.INFO, "evento de aforo", tipo=event.event_type.value, pct=event.percentage)
            return event

    @staticmethod
    def _event(result: FrameResult, kind: AlertType) -> AlertEvent:
        return AlertEvent(event_type=kind, zone_id=result.zone_id, zone_name=result.zone_name, count=result.count,
                          max_capacity=result.max_capacity, percentage=result.percentage,
                          tracker_ids=list(result.tracker_ids), occurred_at=result.captured_at)

    def _save_latest_images(self, result: FrameResult) -> None:
        try:
            self._store.save_image(IMG_ANNOTATED, result.annotated_jpeg, result.captured_at)
            self._store.save_image(IMG_CLEAN, result.clean_jpeg, result.captured_at)
        except Exception:  # noqa: BLE001
            logger.exception("no se pudieron guardar las imágenes recientes")
