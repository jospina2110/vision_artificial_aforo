"""App FastAPI: ingesta de la cámara, webhook de Telegram y dashboard editable.

Cloud Run con facturación por solicitud: todo el trabajo ocurre DENTRO de la solicitud (sin BackgroundTasks).
"""
from __future__ import annotations

import hmac
import logging
import threading
import time
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import ValidationError

from config import Settings, configure_logging, get_settings, log_event
from models import IngestResponse, ZonePolygon, ZoneUpdate, format_validation_error
from services.ai_analyst_service import AiAnalystService, GeminiVertexClient
from services.history_service import HistoryService, summarize_buckets
from services.occupancy_service import OccupancyService
from services.store_service import IMG_ANNOTATED, IMG_CLEAN, FirestoreStore, Store
from services.telegram_service import TelegramCommandHandler, TelegramService
from services.vision_service import InvalidFrameError, VisionService

configure_logging()
logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
IMAGE_KINDS = {"annotated": IMG_ANNOTATED, "clean": IMG_CLEAN}


class TtlCache:
    """Caché mínima en memoria: evita que el dashboard abierto agote las lecturas gratuitas de Firestore."""

    def __init__(self, ttl_s: float) -> None:
        self._ttl, self._value, self._at = ttl_s, None, float("-inf")
        self._lock = threading.Lock()

    def get(self, loader):
        with self._lock:
            if time.monotonic() - self._at > self._ttl:
                self._value, self._at = loader(), time.monotonic()
            return self._value

    def invalidate(self) -> None:
        with self._lock:
            self._at = float("-inf")


@dataclass
class Container:
    settings: Settings
    vision: VisionService | None
    store: Store
    occupancy: OccupancyService
    history: HistoryService
    telegram_handler: TelegramCommandHandler | None
    pipeline_lock: threading.Lock
    history_cache: TtlCache = field(default_factory=lambda: TtlCache(60.0))

    def process_frame(self, jpeg: bytes, device_id: str) -> IngestResponse:
        with self.pipeline_lock:  # ByteTrack + histéresis tienen estado: fotogramas en orden
            zone = self.occupancy.get_zone()
            result = self.vision.process_frame(jpeg, zone)
            self.occupancy.handle_result(result, zone)
            state = self.occupancy.get_state()
        log_event(logger, logging.INFO, "fotograma procesado", count=result.count, pct=result.percentage,
                  detections=result.total_detections, inference_ms=result.inference_ms, device=device_id)
        return IngestResponse(count=result.count, max_capacity=result.max_capacity, percentage=result.percentage,
                              alert_active=state.alert_active, tracker_ids=result.tracker_ids)


def build_container(settings: Settings) -> Container:
    settings.validate_runtime()
    store = FirestoreStore(settings)
    telegram = TelegramService(settings)
    history = HistoryService(settings, store)
    occupancy = OccupancyService(settings, store, telegram, history)
    analyst = AiAnalystService(settings, GeminiVertexClient(settings), occupancy, history, store)
    handler = TelegramCommandHandler(settings, telegram, occupancy, store, history, analyst)
    return Container(settings, VisionService(settings), store, occupancy, history, handler, threading.Lock())


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.container = build_container(get_settings())
    log_event(logger, logging.INFO, "servicio iniciado")
    yield


app = FastAPI(title="Aforo", version="2.0.0", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def _container(request: Request) -> Container:
    return request.app.state.container


def _secure_equals(provided: str | None, expected: str) -> bool:
    return bool(provided) and bool(expected) and hmac.compare_digest(provided.encode(), expected.encode())


async def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    if not _secure_equals(x_api_key, _container(request).settings.api_key):
        raise HTTPException(status_code=401, detail="API key inválida")


async def require_dashboard_key(request: Request, x_dashboard_key: str | None = Header(default=None)) -> None:
    if not _secure_equals(x_dashboard_key, _container(request).settings.dashboard_token):
        raise HTTPException(status_code=401, detail="Clave de dashboard inválida")


# ------------------------------ cámara ------------------------------
@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/api/v1/ingest-frame", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
async def ingest_frame(request: Request, x_device_id: str | None = Header(default=None)) -> IngestResponse:
    container = _container(request)
    body = await request.body()
    if not body or len(body) > container.settings.max_frame_bytes:
        raise HTTPException(status_code=413 if body else 400, detail="Tamaño de imagen inválido")
    if body[:2] != b"\xff\xd8":
        raise HTTPException(status_code=415, detail="Se esperaba un JPEG")
    try:
        return await run_in_threadpool(container.process_frame, body, (x_device_id or "camara")[:64])
    except InvalidFrameError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ------------------------------ Telegram ------------------------------
@app.post("/telegram/webhook")
async def telegram_webhook(request: Request, x_telegram_bot_api_secret_token: str | None = Header(default=None)) -> dict:
    container = _container(request)
    if not _secure_equals(x_telegram_bot_api_secret_token, container.settings.telegram_webhook_secret):
        raise HTTPException(status_code=401, detail="Secret token inválido")
    update = await request.json()
    await run_in_threadpool(container.telegram_handler.handle_update, update)  # captura sus propios errores
    return {"ok": True}


# ------------------------------ dashboard ------------------------------
@app.get("/", include_in_schema=False)
def dashboard_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "dashboard.html", headers={"Cache-Control": "no-store"})


def _zone_json(zone: ZonePolygon) -> dict:
    return {"name": zone.name, "max_capacity": zone.max_capacity, "alert_threshold_pct": zone.alert_threshold_pct,
            "normalize_threshold_pct": zone.normalize_threshold_pct, "points": [list(p) for p in zone.points],
            "frame_width": zone.frame_width, "frame_height": zone.frame_height,
            "updated_by": zone.updated_by, "updated_at": zone.updated_at}


@app.get("/api/dashboard/summary", dependencies=[Depends(require_dashboard_key)])
async def dashboard_summary(request: Request) -> dict:
    c = _container(request)

    def load_history() -> dict:
        today = c.history.today_hourly()
        return {
            "today": summarize_buckets(today, ZoneInfo(c.settings.timezone))[0].model_dump() if today else None,
            "hourly_today": [{"hora": b.hora, "max_count": b.max_count, "avg_pct": b.avg_pct, "alerts": b.alerts}
                             for b in today],
            "alerts": [a.model_dump(mode="json") for a in c.store.list_alerts(12)],
        }

    def build() -> dict:
        zone, state = c.occupancy.get_zone(), c.occupancy.get_state()  # ambos en memoria: 0 lecturas
        return {"zone": _zone_json(zone), "state": state.model_dump(mode="json"), **c.history_cache.get(load_history)}

    return await run_in_threadpool(build)


@app.get("/api/dashboard/image/{kind}", dependencies=[Depends(require_dashboard_key)])
async def dashboard_image(kind: str, request: Request) -> Response:
    name = IMAGE_KINDS.get(kind)
    if name is None:
        raise HTTPException(status_code=404)
    found = await run_in_threadpool(_container(request).store.get_image, name)
    if not found:
        raise HTTPException(status_code=404, detail="Aún no hay imagen")
    jpeg, captured = found
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Captured-At": captured.isoformat()})


@app.get("/api/dashboard/alerts/{alert_id}/photo", dependencies=[Depends(require_dashboard_key)])
async def dashboard_alert_photo(alert_id: str, request: Request) -> Response:
    if not alert_id.isalnum() or len(alert_id) > 40:
        raise HTTPException(status_code=404)
    photo = await run_in_threadpool(_container(request).store.get_alert_photo, alert_id)
    if photo is None:
        raise HTTPException(status_code=404, detail="Foto no encontrada (¿expiró?)")
    return Response(photo, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.put("/api/dashboard/zone", dependencies=[Depends(require_dashboard_key)])
async def dashboard_update_zone(update: ZoneUpdate, request: Request) -> dict:
    c = _container(request)
    current = c.occupancy.get_zone()
    try:
        zone = ZonePolygon.model_validate({
            **current.model_dump(), "name": update.name.strip(), "max_capacity": update.max_capacity,
            "alert_threshold_pct": update.alert_threshold_pct, "points": update.points,
            "updated_by": "dashboard", "updated_at": None,
        })
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=format_validation_error(exc)) from exc
    zone = zone.model_copy(update={"updated_at": datetime.now(timezone.utc)})
    await run_in_threadpool(c.occupancy.update_zone, zone)
    return _zone_json(zone)
