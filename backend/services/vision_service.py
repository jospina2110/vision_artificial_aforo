"""Inferencia ONNX (YOLO11n) + ByteTrack + PolygonZone + anonimización facial + anotación."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import onnxruntime as ort
import supervision as sv

from config import Settings, log_event
from models import FrameResult, ZonePolygon

logger = logging.getLogger(__name__)

PERSON_CLASS_ID = 0
COLOR_OK = (0, 200, 0)  # BGR verde
COLOR_ALERT = (0, 0, 255)  # BGR rojo
COLOR_OUTSIDE = (160, 160, 160)
JPEG_QUALITY = 85


class InvalidFrameError(ValueError):
    """El payload recibido no es una imagen JPEG decodificable."""


# ----------------------------------------------------------------------------
# Funciones puras (fáciles de probar)
# ----------------------------------------------------------------------------
def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Redimensiona manteniendo proporción y rellena a size x size. Devuelve (img, ratio, (pad_x, pad_y))."""
    h, w = image.shape[:2]
    ratio = min(size / h, size / w)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (new_w, new_h) != (w, h) else image
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, ratio, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """NMS en NumPy. boxes en formato xyxy. Devuelve índices conservados."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=int)


def decode_person_detections(
    raw: np.ndarray,
    ratio: float,
    pad: tuple[int, int],
    frame_shape: tuple[int, int],
    conf_threshold: float,
    iou_threshold: float,
) -> sv.Detections:
    """Decodifica la salida YOLO11 (1, 4+nc, N) conservando solo la clase `person` (0)."""
    preds = np.squeeze(raw, axis=0)
    if preds.shape[0] < preds.shape[1]:  # (4+nc, N) -> (N, 4+nc)
        preds = preds.T
    scores = preds[:, 4 + PERSON_CLASS_ID]
    keep = scores >= conf_threshold
    if not np.any(keep):
        return sv.Detections.empty()
    preds, scores = preds[keep], scores[keep]
    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    pad_x, pad_y = pad
    frame_h, frame_w = frame_shape
    x1 = np.clip((cx - w / 2 - pad_x) / ratio, 0, frame_w)
    y1 = np.clip((cy - h / 2 - pad_y) / ratio, 0, frame_h)
    x2 = np.clip((cx + w / 2 - pad_x) / ratio, 0, frame_w)
    y2 = np.clip((cy + h / 2 - pad_y) / ratio, 0, frame_h)
    boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
    idx = nms(boxes, scores, iou_threshold)
    return sv.Detections(
        xyxy=boxes[idx],
        confidence=scores[idx].astype(np.float32),
        class_id=np.zeros(len(idx), dtype=int),
    )


def anonymize_faces(frame: np.ndarray, xyxy: np.ndarray, fraction: float = 0.35) -> None:
    """Desenfoque gaussiano (in-place) del `fraction` superior de cada bounding box (región del rostro)."""
    h, w = frame.shape[:2]
    for box in np.asarray(xyxy, dtype=float).reshape(-1, 4):
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(w, int(round(box[2]))), min(h, int(round(box[3])))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        end_y = min(y2, y1 + max(1, int(round((y2 - y1) * fraction))))
        roi = frame[y1:end_y, x1:x2]
        k = max(15, int(max(roi.shape[:2]) * 0.6)) | 1  # kernel impar y proporcional al tamaño
        blurred = cv2.GaussianBlur(roi, (k, k), 0)
        frame[y1:end_y, x1:x2] = cv2.GaussianBlur(blurred, (k, k), 0)  # doble pasada: no reversible


def _label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y = max(y, th + base + 2)
    cv2.rectangle(img, (x, y - th - base - 2), (x + tw + 4, y), color, -1)
    cv2.putText(img, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def annotate_frame(
    frame: np.ndarray,
    polygon: np.ndarray,
    in_zone: sv.Detections,
    outside: sv.Detections,
    count: int,
    capacity: int,
    percentage: float,
    alert_threshold: float,
) -> np.ndarray:
    """Dibuja polígono (verde <umbral, rojo >=umbral), recuadros, #ID y barra superior de aforo."""
    out = frame.copy()
    color = COLOR_ALERT if percentage >= alert_threshold else COLOR_OK
    overlay = out.copy()
    cv2.fillPoly(overlay, [polygon.astype(np.int32)], color)
    out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
    cv2.polylines(out, [polygon.astype(np.int32)], True, color, 2, cv2.LINE_AA)

    for box in outside.xyxy.astype(int):
        cv2.rectangle(out, (box[0], box[1]), (box[2], box[3]), COLOR_OUTSIDE, 1)
    ids = in_zone.tracker_id if in_zone.tracker_id is not None else []
    for box, tid in zip(in_zone.xyxy.astype(int), ids):
        cv2.rectangle(out, (box[0], box[1]), (box[2], box[3]), color, 2)
        _label(out, f"#{int(tid)}", int(box[0]), int(box[1]), color)

    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (25, 25, 25), -1)
    cv2.putText(
        out, f"Aforo: {count} / {capacity} ({percentage:.0f}%)", (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
    )
    return out


def encode_jpeg(image: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("No se pudo codificar la imagen JPEG")
    return buf.tobytes()


# ----------------------------------------------------------------------------
# Servicio
# ----------------------------------------------------------------------------
class VisionService:
    def __init__(self, settings: Settings) -> None:
        self._s = settings
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = settings.onnx_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(settings.model_path, opts, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        out_shape = self._session.get_outputs()[0].shape
        if len(out_shape) != 3:
            raise RuntimeError(f"Salida ONNX inesperada {out_shape}; exporta yolo11n sin NMS integrado")
        self._lock = threading.Lock()
        self._tracker = self._new_tracker()
        self._zone_key: tuple | None = None
        self._zone: sv.PolygonZone | None = None
        log_event(logger, logging.INFO, "modelo ONNX cargado", model=settings.model_path, output_shape=str(out_shape))

    def _new_tracker(self) -> sv.ByteTrack:
        s = self._s
        return sv.ByteTrack(
            track_activation_threshold=s.track_activation_threshold,
            lost_track_buffer=s.lost_track_buffer,
            minimum_matching_threshold=s.minimum_matching_threshold,
            frame_rate=s.tracker_frame_rate,
            minimum_consecutive_frames=1,
        )

    def reset_tracking(self) -> None:
        with self._lock:
            self._tracker.reset()

    def _scaled_polygon(self, zone: ZonePolygon, frame_w: int, frame_h: int) -> np.ndarray:
        sx, sy = frame_w / zone.frame_width, frame_h / zone.frame_height
        return np.array([[round(x * sx), round(y * sy)] for x, y in zone.points], dtype=np.int32)

    def _get_zone(self, polygon: np.ndarray) -> sv.PolygonZone:
        key = tuple(map(tuple, polygon.tolist()))
        if key != self._zone_key or self._zone is None:
            self._zone = sv.PolygonZone(
                polygon=polygon, triggering_anchors=(sv.Position[self._s.zone_anchor],)
            )
            self._zone_key = key
        return self._zone

    def _detect(self, frame: np.ndarray) -> sv.Detections:
        blob, ratio, pad = letterbox(frame, self._s.imgsz)
        tensor = np.ascontiguousarray(blob[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
        raw = self._session.run(None, {self._input_name: tensor})[0]
        return decode_person_detections(
            raw, ratio, pad, frame.shape[:2], self._s.conf_threshold, self._s.iou_threshold
        )

    def process_frame(self, jpeg: bytes, zone: ZonePolygon) -> FrameResult:
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise InvalidFrameError("JPEG inválido")
        frame_h, frame_w = frame.shape[:2]
        started = time.perf_counter()

        with self._lock:  # el estado de ByteTrack vive en RAM: procesamiento secuencial
            detections = self._detect(frame)
            tracked = self._tracker.update_with_detections(detections)
        inference_ms = (time.perf_counter() - started) * 1000

        polygon = self._scaled_polygon(zone, frame_w, frame_h)
        if len(tracked):
            mask = self._get_zone(polygon).trigger(tracked)
        else:
            mask = np.zeros(0, dtype=bool)
        in_zone, outside = tracked[mask], tracked[~mask]
        ids = sorted(int(t) for t in (in_zone.tracker_id if in_zone.tracker_id is not None else []))
        count = len(ids)
        percentage = round(count / zone.max_capacity * 100, 1)

        # PRIVACIDAD: se anonimiza ANTES de generar cualquier imagen de salida
        face_boxes = np.vstack([detections.xyxy.reshape(-1, 4), tracked.xyxy.reshape(-1, 4)])
        anonymize_faces(frame, face_boxes, self._s.face_blur_fraction)
        clean_jpeg = encode_jpeg(frame)
        annotated = annotate_frame(
            frame, polygon, in_zone, outside, count, zone.max_capacity, percentage, zone.alert_threshold_pct
        )
        return FrameResult(
            captured_at=datetime.now(timezone.utc),
            zone_id=zone.zone_id,
            zone_name=zone.name,
            count=count,
            max_capacity=zone.max_capacity,
            percentage=percentage,
            tracker_ids=ids,
            total_detections=len(detections),
            inference_ms=round(inference_ms, 1),
            annotated_jpeg=encode_jpeg(annotated),
            clean_jpeg=clean_jpeg,
        )
