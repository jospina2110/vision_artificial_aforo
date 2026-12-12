"""Modelos Pydantic del dominio."""
from __future__ import annotations

import re
from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

MIN_POLYGON_AREA_PX2 = 400.0
Point = tuple[int, int]


def _cross(o: Point, a: Point, b: Point) -> int:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _on_segment(p: Point, q: Point, r: Point) -> bool:
    return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])


def segments_intersect(p1: Point, p2: Point, p3: Point, p4: Point) -> bool:
    d1, d2 = _cross(p3, p4, p1), _cross(p3, p4, p2)
    d3, d4 = _cross(p1, p2, p3), _cross(p1, p2, p4)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True
    return (
        (d1 == 0 and _on_segment(p3, p1, p4))
        or (d2 == 0 and _on_segment(p3, p2, p4))
        or (d3 == 0 and _on_segment(p1, p3, p2))
        or (d4 == 0 and _on_segment(p1, p4, p2))
    )


def polygon_area(points: list[Point]) -> float:
    s = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def is_self_intersecting(points: list[Point]) -> bool:
    n = len(points)
    for i in range(n):
        a1, a2 = points[i], points[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue  # aristas adyacentes comparten un vértice
            if segments_intersect(a1, a2, points[j], points[(j + 1) % n]):
                return True
    return False


class ZonePolygon(BaseModel):
    """Zona de aforo: polígono en coordenadas de imagen (px) + capacidad máxima."""

    zone_id: str
    name: str = "Zona principal"
    points: list[Point]
    max_capacity: int = Field(gt=0, le=100_000)
    alert_threshold_pct: float = Field(default=80.0, ge=50.0, le=100.0)
    frame_width: int = 640
    frame_height: int = 480
    updated_at: datetime | None = None
    updated_by: str | None = None

    @field_validator("points")
    @classmethod
    def _min_points(cls, v: list[Point]) -> list[Point]:
        if len(v) < 3:
            raise ValueError("El polígono necesita al menos 3 vértices")
        if len(v) > 12:
            raise ValueError("El polígono admite máximo 12 vértices")
        return v

    @property
    def normalize_threshold_pct(self) -> float:
        """Umbral de normalización (histéresis): 5 puntos por debajo del umbral de alerta."""
        return max(1.0, self.alert_threshold_pct - 5.0)

    @model_validator(mode="after")
    def _validate_geometry(self) -> "ZonePolygon":
        for x, y in self.points:
            if not (0 <= x <= self.frame_width and 0 <= y <= self.frame_height):
                raise ValueError(
                    f"El punto ({x},{y}) está fuera de la imagen "
                    f"(0-{self.frame_width} x 0-{self.frame_height})"
                )
        if len(set(self.points)) != len(self.points):
            raise ValueError("Hay vértices repetidos")
        if polygon_area(self.points) < MIN_POLYGON_AREA_PX2:
            raise ValueError("El área del polígono es demasiado pequeña o degenerada")
        if is_self_intersecting(self.points):
            raise ValueError("El polígono se cruza consigo mismo; ordena los vértices en secuencia")
        return self

    # ---- Conversión de/hacia texto y Firestore (Firestore no admite arrays anidados) ----
    @classmethod
    def parse_points(cls, text: str) -> list[Point]:
        """Convierte 'x1,y1;x2,y2;...' en lista de puntos. Lanza ValueError si el formato es inválido."""
        chunks = [c.strip() for c in text.strip().split(";") if c.strip()]
        if not chunks:
            raise ValueError("Formato esperado: x1,y1;x2,y2;x3,y3;x4,y4")
        points: list[Point] = []
        for chunk in chunks:
            nums = re.findall(r"-?\d+", chunk)
            if len(nums) != 2 or not re.fullmatch(r"\s*\(?\s*-?\d+\s*,\s*-?\d+\s*\)?\s*", chunk):
                raise ValueError(f"Vértice inválido: '{chunk}'. Usa el formato x,y")
            points.append((int(nums[0]), int(nums[1])))
        return points

    def with_points(self, points: list[Point], updated_by: str | None = None) -> "ZonePolygon":
        data = self.model_dump()
        data.update(points=points, updated_by=updated_by, updated_at=datetime.now().astimezone())
        return ZonePolygon.model_validate(data)

    def to_document(self) -> dict:
        data = self.model_dump()
        data["points"] = [{"x": x, "y": y} for x, y in self.points]
        return data

    @classmethod
    def from_document(cls, doc: dict) -> "ZonePolygon":
        data = dict(doc)
        data["points"] = [(int(p["x"]), int(p["y"])) for p in data["points"]]
        return cls.model_validate(data)


class ZoneState(BaseModel):
    """Estado vivo de la zona (histéresis + métricas) persistido en Firestore."""

    zone_id: str
    current_count: int = 0
    max_capacity: int = 1
    percentage: float = 0.0
    tracker_ids: list[int] = Field(default_factory=list)
    alert_active: bool = False
    last_frame_at: datetime | None = None
    last_alert_at: datetime | None = None
    last_normalized_at: datetime | None = None
    last_alert_id: str | None = None


class AlertType(str, Enum):
    ALERT = "ALERTA"
    NORMALIZED = "NORMALIZACION"


class AlertEvent(BaseModel):
    event_type: AlertType
    zone_id: str
    zone_name: str
    count: int
    max_capacity: int
    percentage: float
    tracker_ids: list[int] = Field(default_factory=list)
    occurred_at: datetime
    alert_id: str | None = None


class AlertRecord(BaseModel):
    """Alerta guardada (sin los bytes de la foto)."""

    id: str
    occurred_at: datetime
    zone_name: str
    count: int
    max_capacity: int
    percentage: float
    tracker_ids: list[int] = Field(default_factory=list)


class FrameResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    captured_at: datetime
    zone_id: str
    zone_name: str
    count: int
    max_capacity: int
    percentage: float
    tracker_ids: list[int]
    total_detections: int
    inference_ms: float
    annotated_jpeg: bytes = Field(repr=False)
    clean_jpeg: bytes = Field(repr=False)  # rostros difuminados, sin overlays (editor de zona)


class HourBucket(BaseModel):
    """Acumulado por hora local: base del historial, KPIs y preguntas del bot."""

    key: str
    zone_id: str
    fecha: str  # YYYY-MM-DD (hora local)
    hora: int
    n: int = 0
    sum_pct: float = 0.0
    max_count: int = 0
    max_pct: float = 0.0
    peak_at: datetime | None = None
    alerts: int = 0
    expira_en: datetime | None = None

    def add(self, count: int, pct: float, at: datetime, alert: bool) -> None:
        self.n += 1
        self.sum_pct += pct
        if count > self.max_count or self.peak_at is None:
            self.max_count, self.peak_at = count, at
        self.max_pct = max(self.max_pct, pct)
        self.alerts += 1 if alert else 0

    @property
    def avg_pct(self) -> float:
        return round(self.sum_pct / self.n, 1) if self.n else 0.0


class DaySummary(BaseModel):
    fecha: str
    pico_conteo: int
    hora_pico: str
    promedio_ocupacion_pct: float
    total_alertas: int
    lecturas: int


class ZoneUpdate(BaseModel):
    """Cuerpo del PUT del dashboard."""

    name: str = Field(min_length=1, max_length=60)
    max_capacity: int = Field(gt=0, le=100_000)
    alert_threshold_pct: float = Field(ge=50.0, le=100.0)
    points: list[tuple[int, int]]


class IngestResponse(BaseModel):
    status: str = "ok"
    count: int
    max_capacity: int
    percentage: float
    alert_active: bool
    tracker_ids: list[int]


def format_validation_error(exc: ValidationError) -> str:
    return "; ".join(str(e["msg"]).removeprefix("Value error, ") for e in exc.errors())
