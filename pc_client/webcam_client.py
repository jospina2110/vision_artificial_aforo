"""Cliente de cámara para PC (webcam USB / integrada) -> Cloud Run.

Reemplaza al firmware del ESP32-S3-CAM sin tocar el backend: mismo endpoint, misma API key y misma lógica:
  - Filtro de movimiento por bloques 8x8 (MAD sobre miniatura en gris, nunca sobre bytes JPEG),
    con compensación de iluminación global y umbral adaptativo.
  - Envío cada 1.5 s con movimiento activo; heartbeat cada 60 s con escena estática.
  - HTTPS keep-alive (httpx.Client reutiliza la conexión TLS).
  - Horario activo por hora local (America/Bogota).

Uso:
  pip install -r pc_client/requirements.txt
  export AFORO_URL=https://TU-SERVICIO-xxxxx-uc.a.run.app AFORO_API_KEY=...
  python pc_client/webcam_client.py --camera 0 --preview
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import httpx
import numpy as np

logger = logging.getLogger("webcam_client")

FRAME_W, FRAME_H = 640, 480          # el polígono de /calibrar y /set_zona usa estas coordenadas
THUMB_W, THUMB_H = 128, 96
BLOCK = 8


@dataclass(frozen=True)
class MotionParams:
    min_block_mad: float = 6.0        # MAD mínimo por bloque (niveles de gris)
    noise_factor: float = 2.5         # umbral adaptativo = max(min, factor * ruido)
    min_changed_blocks: int = 4
    global_light_jump: float = 35.0   # salto de brillo medio => cambio de luz, no movimiento


class MotionDetector:
    """Filtro de movimiento por bloques 8x8 con Diferencia Absoluta Media (MAD)."""

    def __init__(self, params: MotionParams | None = None) -> None:
        self.p = params or MotionParams()
        self._ref: np.ndarray | None = None  # float32 THUMB_H x THUMB_W
        self.noise = 2.0

    @staticmethod
    def thumbnail(frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA).astype(np.float32)

    def update(self, frame_bgr: np.ndarray) -> bool:
        cur = self.thumbnail(frame_bgr)
        if self._ref is None:
            self._ref = cur.copy()
            return False

        delta = float(cur.mean() - self._ref.mean())  # compensación de iluminación global
        if abs(delta) > self.p.global_light_jump:
            logger.info("salto de iluminación %.1f: se reinicia la referencia", delta)
            self._ref = cur.copy()
            return False

        diff = np.abs(cur - (self._ref + delta))
        # MAD por bloque de 8x8 px: (12, 8, 16, 8) -> promedio sobre los ejes de cada bloque
        blocks = diff.reshape(THUMB_H // BLOCK, BLOCK, THUMB_W // BLOCK, BLOCK).mean(axis=(1, 3))
        threshold = max(self.p.min_block_mad, self.p.noise_factor * self.noise)
        motion = int((blocks > threshold).sum()) >= self.p.min_changed_blocks

        if not motion:  # el ruido de fondo solo se aprende en escenas sin movimiento
            self.noise = 0.95 * self.noise + 0.05 * float(blocks.mean())
        alpha = 1 / 32 if motion else 1 / 8  # fondo más lento durante movimiento
        self._ref += alpha * (cur - self._ref)
        return motion


class Scheduler:
    """Decide cuándo enviar: 1.5 s con movimiento (+ ventana de gracia) o heartbeat de 60 s."""

    def __init__(self, send_interval=1.5, hold=6.0, heartbeat=60.0) -> None:
        self.send_interval, self.hold, self.heartbeat = send_interval, hold, heartbeat
        self._last_send = float("-inf")  # primer heartbeat inmediato
        self._last_motion: float | None = None

    def decide(self, now: float, motion: bool) -> str | None:
        if motion:
            self._last_motion = now
        active = self._last_motion is not None and now - self._last_motion <= self.hold
        if active and now - self._last_send >= self.send_interval:
            return "motion"
        if now - self._last_send >= self.heartbeat:
            return "heartbeat"
        return None

    def mark_sent(self, now: float) -> None:
        self._last_send = now


def parse_hours(text: str) -> tuple[int, int]:
    start, _, end = text.partition("-")
    s, e = int(start), int(end)
    if not (0 <= s <= 23 and 1 <= e <= 24 and s < e):
        raise argparse.ArgumentTypeError("Usa el formato 6-22 (inicio 0-23, fin 1-24, inicio < fin)")
    return s, e


def open_camera(index: int | str) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara '{index}'. Prueba otro índice (--camera 1) o cierra otras apps que la usen.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def read_fresh(cap: cv2.VideoCapture) -> np.ndarray | None:
    """Descarta fotogramas viejos del búfer del driver y devuelve uno reciente de 640x480."""
    for _ in range(2):
        cap.grab()
    ok, frame = cap.retrieve()
    if not ok or frame is None:
        return None
    if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
        frame = cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    return frame


class FrameUploader:
    def __init__(self, base_url: str, api_key: str, device_id: str) -> None:
        self._url = base_url.rstrip("/") + "/api/v1/ingest-frame"
        self._headers = {"Content-Type": "image/jpeg", "X-API-Key": api_key, "X-Device-Id": device_id}
        self._client = httpx.Client(timeout=httpx.Timeout(15.0, connect=8.0), http2=False)

    def send(self, jpeg: bytes, reason: str) -> bool:
        for attempt in (1, 2):
            try:
                t0 = time.perf_counter()
                resp = self._client.post(self._url, content=jpeg, headers={**self._headers, "X-Frame-Reason": reason})
                ms = (time.perf_counter() - t0) * 1000
                if resp.status_code == 200:
                    logger.info("HTTP 200 en %.0f ms (%d bytes, %s) %s", ms, len(jpeg), reason, resp.text)
                    return True
                logger.warning("HTTP %d: %s", resp.status_code, resp.text[:200])
                if resp.status_code in (400, 401, 413, 415, 422):
                    return False  # error permanente: reintentar no ayuda
            except httpx.HTTPError as exc:
                logger.warning("error de red (%s) intento %d", exc.__class__.__name__, attempt)
        return False

    def close(self) -> None:
        self._client.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cliente webcam para el sistema de aforo")
    ap.add_argument("--url", default=os.getenv("AFORO_URL"), help="URL base de Cloud Run (o env AFORO_URL)")
    ap.add_argument("--api-key", default=os.getenv("AFORO_API_KEY"), help="API key (o env AFORO_API_KEY)")
    ap.add_argument("--camera", default="0", help="Índice de la cámara (0, 1, ...) o ruta/URL de video")
    ap.add_argument("--device-id", default="pc-webcam-01")
    ap.add_argument("--jpeg-quality", type=int, default=75)
    ap.add_argument("--sample-ms", type=int, default=500, help="Cada cuánto se analiza movimiento")
    ap.add_argument("--active-hours", type=parse_hours, default=(0, 24), help="Horario activo local, ej. 6-22")
    ap.add_argument("--timezone", default="America/Bogota")
    ap.add_argument("--preview", action="store_true", help="Muestra una ventana local (q para salir)")
    ap.add_argument("--dry-run", action="store_true", help="No envía nada; solo muestra decisiones de movimiento")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if not args.dry_run and (not args.url or not args.api_key):
        ap.error("Faltan --url y --api-key (o variables AFORO_URL / AFORO_API_KEY)")

    camera: int | str = int(args.camera) if args.camera.isdigit() else args.camera
    tz, (h_start, h_end) = ZoneInfo(args.timezone), args.active_hours
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    cap = open_camera(camera)
    detector, scheduler = MotionDetector(), Scheduler()
    uploader = None if args.dry_run else FrameUploader(args.url, args.api_key, args.device_id)
    failures = camera_failures = 0
    logger.info("cámara lista; horario activo %02d:00-%02d:00 (%s)", h_start, h_end, args.timezone)

    try:
        while not stop["flag"]:
            loop_start = time.monotonic()
            if not (h_start <= datetime.now(tz).hour < h_end):
                time.sleep(30)
                continue

            frame = read_fresh(cap)
            if frame is None:
                camera_failures += 1
                logger.warning("captura fallida (%d)", camera_failures)
                if camera_failures >= 10:  # reabrir la cámara (desconexión USB, suspensión, etc.)
                    cap.release()
                    time.sleep(2)
                    try:
                        cap, camera_failures = open_camera(camera), 0
                    except RuntimeError as exc:
                        logger.error("%s", exc)
                time.sleep(0.5)
                continue
            camera_failures = 0

            now = time.monotonic()
            motion = detector.update(frame)
            reason = scheduler.decide(now, motion)
            if reason:
                if uploader is None:
                    logger.info("[dry-run] enviaría (%s)", reason)
                    ok = True
                else:
                    ok_encode, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
                    ok = ok_encode and uploader.send(buf.tobytes(), reason)
                scheduler.mark_sent(time.monotonic())
                failures = 0 if ok else failures + 1
                if failures >= 20:
                    logger.error("20 envíos fallidos seguidos; revisa URL/API key/conexión")
                    failures = 0
                    time.sleep(10)

            if args.preview:
                view = frame.copy()
                cv2.putText(view, f"mov={motion} ruido={detector.noise:.1f}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Aforo - webcam (q para salir)", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            time.sleep(max(0.0, args.sample_ms / 1000 - (time.monotonic() - loop_start)))
    finally:
        cap.release()
        if uploader:
            uploader.close()
        if args.preview:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
