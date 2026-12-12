"""Historial por hora (Firestore) y KPIs diarios."""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from config import Settings
from models import DaySummary, FrameResult, HourBucket
from services.store_service import Store, retention_deadline

logger = logging.getLogger(__name__)


def bucket_key(zone_id: str, local: datetime) -> str:
    return f"{zone_id}_{local:%Y%m%d%H}"


def summarize_buckets(buckets: list[HourBucket], tz: ZoneInfo) -> list[DaySummary]:
    """Agrupa buckets por fecha local y calcula pico, hora pico, promedio (ponderado por lecturas) y alertas."""
    by_day: dict[str, list[HourBucket]] = defaultdict(list)
    for b in buckets:
        by_day[b.fecha].append(b)
    out: list[DaySummary] = []
    for fecha in sorted(by_day):
        items = by_day[fecha]
        peak = max(items, key=lambda b: (b.max_count, -b.hora))
        n = sum(b.n for b in items)
        out.append(DaySummary(
            fecha=fecha,
            pico_conteo=peak.max_count,
            hora_pico=peak.peak_at.astimezone(tz).strftime("%H:%M") if peak.peak_at else f"{peak.hora:02d}:00",
            promedio_ocupacion_pct=round(sum(b.sum_pct for b in items) / n, 1) if n else 0.0,
            total_alertas=sum(b.alerts for b in items),
            lecturas=n,
        ))
    return out


class HistoryService:
    """Acumula en RAM el bucket de la hora actual y lo vuelca a Firestore (~1 escritura/min)."""

    def __init__(self, settings: Settings, store: Store, clock=time.monotonic) -> None:
        self._s, self._store, self._clock = settings, store, clock
        self._tz = ZoneInfo(settings.timezone)
        self._lock = threading.Lock()
        self._current: HourBucket | None = None
        self._dirty = False
        self._last_flush = float("-inf")

    def record(self, result: FrameResult, local_now: datetime, is_alert: bool) -> None:
        key = bucket_key(result.zone_id, local_now)
        with self._lock:
            if self._current is None or self._current.key != key:
                self._flush_locked()
                self._current = self._load_or_new(key, result.zone_id, local_now)
            self._current.add(result.count, result.percentage, result.captured_at, is_alert)
            self._dirty = True
            if is_alert or self._clock() - self._last_flush >= self._s.history_flush_interval_s:
                self._flush_locked()

    def _load_or_new(self, key: str, zone_id: str, local_now: datetime) -> HourBucket:
        try:
            existing = self._store.get_bucket(key)  # evita pisar datos si la instancia se reinició en la hora
            if existing:
                return existing
        except Exception:  # noqa: BLE001
            logger.exception("no se pudo leer el bucket horario")
        return HourBucket(
            key=key, zone_id=zone_id, fecha=f"{local_now:%Y-%m-%d}", hora=local_now.hour,
            expira_en=retention_deadline(local_now, self._s.history_retention_days),
        )

    def _flush_locked(self) -> None:
        if self._current is None or not self._dirty:
            return
        try:
            self._store.save_bucket(self._current)
            self._dirty, self._last_flush = False, self._clock()
        except Exception:  # noqa: BLE001
            logger.exception("no se pudo guardar el bucket horario")

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    # ---- lectura ----
    def _buckets_since(self, days: int) -> list[HourBucket]:
        """Buckets de Firestore + el de la hora en curso (en RAM), sin forzar escrituras al leer."""
        since = (datetime.now(self._tz).date() - timedelta(days=days - 1)).isoformat()
        stored = {b.key: b for b in self._store.list_buckets(since)}
        with self._lock:
            if self._current is not None and self._current.fecha >= since:
                stored[self._current.key] = self._current.model_copy(deep=True)
        return sorted(stored.values(), key=lambda b: (b.fecha, b.hora))

    def recent_buckets(self, days: int) -> list[HourBucket]:
        return self._buckets_since(days)

    def daily_summaries(self, days: int) -> list[DaySummary]:
        return summarize_buckets(self._buckets_since(days), self._tz)

    def today(self) -> DaySummary | None:
        today = datetime.now(self._tz).date().isoformat()
        return next((d for d in self.daily_summaries(1) if d.fecha == today), None)

    def today_hourly(self) -> list[HourBucket]:
        today = datetime.now(self._tz).date().isoformat()
        return [b for b in self._buckets_since(1) if b.fecha == today]
