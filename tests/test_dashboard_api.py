"""API del dashboard: autenticación, edición de zona/capacidad y fotos de alerta."""
from __future__ import annotations

import threading
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from conftest import FakeNotifier, MemStore, make_frame, make_zone
from config import Settings
import main
from services.history_service import HistoryService
from services.occupancy_service import OccupancyService

KEY = {"X-Dashboard-Key": "secreto-dashboard"}


@pytest.fixture
def client():
    s = Settings(api_key="k", dashboard_token="secreto-dashboard", telegram_webhook_secret="w", latest_image_interval_s=0)
    store = MemStore()
    hist = HistoryService(s, store)
    occ = OccupancyService(s, store, FakeNotifier(), hist)
    main.app.state.container = main.Container(s, None, store, occ, hist, None, threading.Lock())
    occ.handle_result(make_frame(9, at=datetime.now(timezone.utc)), occ.get_zone())  # genera alerta + foto + imágenes
    return TestClient(main.app)  # sin lifespan: el contenedor ya está inyectado


def test_dashboard_requires_key(client):
    assert client.get("/api/dashboard/summary").status_code == 401
    assert client.get("/api/dashboard/summary", headers={"X-Dashboard-Key": "mal"}).status_code == 401
    assert client.put("/api/dashboard/zone", json={}).status_code == 401
    assert client.get("/api/dashboard/image/annotated").status_code == 401
    assert client.get("/").status_code == 200  # la página es estática; los datos exigen clave


def test_summary_has_state_alerts_and_today(client):
    d = client.get("/api/dashboard/summary", headers=KEY).json()
    assert d["state"]["current_count"] == 9 and d["state"]["alert_active"] is True
    assert d["zone"]["max_capacity"] == 10 and d["zone"]["alert_threshold_pct"] == 80
    assert len(d["alerts"]) == 1 and d["today"]["total_alertas"] == 1 and d["hourly_today"]


def test_alert_photo_and_images(client):
    aid = client.get("/api/dashboard/summary", headers=KEY).json()["alerts"][0]["id"]
    r = client.get(f"/api/dashboard/alerts/{aid}/photo", headers=KEY)
    assert r.status_code == 200 and r.content == b"\xff\xd8ann" and r.headers["content-type"] == "image/jpeg"
    assert client.get("/api/dashboard/alerts/nope/photo", headers=KEY).status_code == 404
    assert client.get("/api/dashboard/alerts/../x/photo", headers=KEY).status_code in (404, 405)
    assert client.get("/api/dashboard/image/clean", headers=KEY).content == b"\xff\xd8clean"
    assert client.get("/api/dashboard/image/other", headers=KEY).status_code == 404


def test_update_zone_and_capacity_from_dashboard(client):
    body = {"name": "Sala A", "max_capacity": 25, "alert_threshold_pct": 90,
            "points": [[100, 100], [500, 100], [500, 300], [100, 300]]}
    r = client.put("/api/dashboard/zone", headers=KEY, json=body)
    assert r.status_code == 200 and r.json()["max_capacity"] == 25
    z = main.app.state.container.occupancy.get_zone()
    assert (z.name, z.max_capacity, z.alert_threshold_pct, z.updated_by) == ("Sala A", 25, 90, "dashboard")
    assert z.points[0] == (100, 100) and main.app.state.container.store.zone.max_capacity == 25


@pytest.mark.parametrize("patch,msg", [
    ({"points": [[0, 0], [300, 200], [300, 0], [0, 100]]}, "cruza"),
    ({"points": [[0, 0], [100, 0]]}, ""),
    ({"points": [[0, 0], [900, 0], [900, 100]]}, "fuera"),
    ({"max_capacity": 0}, ""), ({"alert_threshold_pct": 20}, ""), ({"name": ""}, ""),
])
def test_update_zone_rejects_invalid(client, patch, msg):
    body = {"name": "Z", "max_capacity": 5, "alert_threshold_pct": 80, "points": [[80, 80], [560, 80], [560, 400]], **patch}
    r = client.put("/api/dashboard/zone", headers=KEY, json=body)
    assert r.status_code == 422 and msg in str(r.json())
    assert main.app.state.container.occupancy.get_zone().name != "Z"  # no se aplicó nada


def test_ingest_and_webhook_protected(client):
    assert client.post("/api/v1/ingest-frame", content=b"\xff\xd8x").status_code == 401
    assert client.post("/api/v1/ingest-frame", content=b"x", headers={"X-API-Key": "k"}).status_code == 415
    assert client.post("/telegram/webhook", json={}).status_code == 401
