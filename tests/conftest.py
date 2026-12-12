from __future__ import annotations

from datetime import datetime, timezone

import pytest

from models import AlertEvent, AlertRecord, FrameResult, HourBucket, ZonePolygon, ZoneState


class MemStore:
    """Store en memoria con la misma interfaz que FirestoreStore."""

    def __init__(self):
        self.zone = self.state = None
        self.images, self.alerts, self.photos, self.buckets = {}, [], {}, {}

    def get_zone(self, _): return self.zone
    def save_zone(self, z): self.zone = z
    def get_state(self, _): return self.state
    def save_state(self, s): self.state = s
    def save_image(self, name, jpeg, at): self.images[name] = (jpeg, at)
    def get_image(self, name): return self.images.get(name)

    def add_alert(self, event: AlertEvent, jpeg: bytes) -> str:
        aid = f"a{len(self.alerts) + 1}"
        self.alerts.append(AlertRecord(id=aid, occurred_at=event.occurred_at, zone_name=event.zone_name, count=event.count,
                                       max_capacity=event.max_capacity, percentage=event.percentage, tracker_ids=event.tracker_ids))
        self.photos[aid] = jpeg
        return aid

    def list_alerts(self, limit): return list(reversed(self.alerts))[:limit]
    def get_alert_photo(self, aid): return self.photos.get(aid)
    def get_bucket(self, key): return self.buckets.get(key)
    def save_bucket(self, b: HourBucket): self.buckets[b.key] = b.model_copy(deep=True)
    def list_buckets(self, since): return sorted((b for b in self.buckets.values() if b.fecha >= since), key=lambda b: (b.fecha, b.hora))


class FakeNotifier:
    def __init__(self, fail=False):
        self.alerts, self.normalizations, self.fail = [], [], fail

    def send_alert_photo(self, event, jpeg):
        if self.fail:
            raise RuntimeError("telegram caído")
        self.alerts.append((event, jpeg))

    def send_normalization(self, event):
        self.normalizations.append(event)


@pytest.fixture
def store():
    return MemStore()


def make_frame(count, cap=10, at=None):
    return FrameResult(
        captured_at=at or datetime.now(timezone.utc), zone_id="principal", zone_name="Zona_principal", count=count,
        max_capacity=cap, percentage=round(count / cap * 100, 1), tracker_ids=list(range(1, count + 1)),
        total_detections=count, inference_ms=1.0, annotated_jpeg=b"\xff\xd8ann", clean_jpeg=b"\xff\xd8clean",
    )


def make_zone(cap=10, thr=80.0):
    return ZonePolygon(zone_id="principal", name="Zona", points=[(80, 80), (560, 80), (560, 400), (80, 400)],
                       max_capacity=cap, alert_threshold_pct=thr)
