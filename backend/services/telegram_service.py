"""Cliente de Telegram + bot de registros y preguntas."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import httpx

from config import Settings, log_event
from models import AlertEvent
from services.history_service import HistoryService
from services.occupancy_service import OccupancyService
from services.store_service import IMG_ANNOTATED, Store

logger = logging.getLogger(__name__)
CAPTION_LIMIT = 1024


class TelegramError(RuntimeError):
    pass


def escape_markdown(text: str) -> str:
    return re.sub(r"([_*`\[])", r"\\\1", text)


def humanize_elapsed(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"hace {seconds} s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"hace {minutes} min {sec} s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"hace {hours} h {minutes} min"
    return f"hace {hours // 24} d {hours % 24} h"


def format_ids(ids: list[int], limit: int = 30) -> str:
    if not ids:
        return "ninguno"
    return ", ".join(f"#{i}" for i in ids[:limit]) + (f" … (+{len(ids) - limit})" if len(ids) > limit else "")


def format_alert_caption(event: AlertEvent, tz: ZoneInfo, dashboard_url: str = "") -> str:
    local = event.occurred_at.astimezone(tz)
    caption = (
        "🚨 *ALERTA DE AFORO*\n"
        f"*Zona:* {escape_markdown(event.zone_name)}\n"
        f"*Aforo actual:* {event.count} / {event.max_capacity} ({event.percentage:.1f}%)\n"
        f"*IDs activos:* {format_ids(event.tracker_ids)}\n"
        f"*Hora:* {local:%Y-%m-%d %H:%M:%S} (Bogotá)"
    )
    if dashboard_url:
        caption += f"\n[Abrir dashboard]({dashboard_url})"
    return caption[:CAPTION_LIMIT]


class TelegramService:
    """Cliente mínimo de la Bot API (implementa el puerto AlertNotifier)."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None) -> None:
        self._s = settings
        self._base = f"https://api.telegram.org/bot{settings.telegram_bot_token}"
        self._http = http or httpx.Client(timeout=20.0)
        self._tz = ZoneInfo(settings.timezone)

    def _call(self, method: str, **kwargs) -> dict:
        last: Exception | None = None
        for _ in range(2):
            try:
                resp = self._http.post(f"{self._base}/{method}", **kwargs)
                data = resp.json()
                if resp.status_code == 200 and data.get("ok"):
                    return data
                last = TelegramError(f"{method}: {data.get('description', resp.status_code)}")
                if resp.status_code < 500 and resp.status_code != 429:
                    break
            except (httpx.HTTPError, ValueError) as exc:
                last = TelegramError(f"{method}: {exc.__class__.__name__}")
        raise last or TelegramError(method)

    def send_message(self, chat_id: str | int, text: str, parse_mode: str | None = "Markdown") -> None:
        payload = {"chat_id": chat_id, "text": text[:4096], "disable_web_page_preview": True}
        if parse_mode:
            payload["parse_mode"] = parse_mode
        self._call("sendMessage", data=payload)

    def send_photo(self, chat_id: str | int, jpeg: bytes, caption: str, parse_mode: str | None = "Markdown") -> None:
        data = {"chat_id": str(chat_id), "caption": caption[:CAPTION_LIMIT]}
        if parse_mode:
            data["parse_mode"] = parse_mode
        self._call("sendPhoto", data=data, files={"photo": ("aforo.jpg", jpeg, "image/jpeg")})

    def send_alert_photo(self, event: AlertEvent, jpeg: bytes) -> None:
        self.send_photo(self._s.alert_chat_id, jpeg, format_alert_caption(event, self._tz, self._s.public_url))

    def send_normalization(self, event: AlertEvent) -> None:
        local = event.occurred_at.astimezone(self._tz)
        self.send_message(
            self._s.alert_chat_id,
            "✅ *AFORO NORMALIZADO*\n"
            f"*Zona:* {escape_markdown(event.zone_name)}\n"
            f"*Aforo actual:* {event.count} / {event.max_capacity} ({event.percentage:.1f}%)\n"
            f"*Hora:* {local:%Y-%m-%d %H:%M:%S} (Bogotá)",
        )


class TelegramCommandHandler:
    """Bot de solo lectura: estado, fotos, registros y preguntas. La configuración se edita en el dashboard."""

    def __init__(self, settings: Settings, telegram: TelegramService, occupancy: OccupancyService,
                 store: Store, history: HistoryService, analyst) -> None:
        self._s, self._tg, self._occ, self._store, self._hist, self._analyst = (
            settings, telegram, occupancy, store, history, analyst)
        self._tz = ZoneInfo(settings.timezone)

    def help_text(self) -> str:
        text = ("🤖 *Bot de control de aforo*\n"
                "/estado – aforo actual\n/foto – última captura procesada\n"
                "/alertas – últimas alertas\n/ultima\\_alerta – foto de la última alerta\n"
                "/resumen – KPIs de hoy\n/historial – resumen de los últimos 7 días\n/zona – zona y capacidad\n"
                "Pregunta en lenguaje natural, p. ej. _¿A qué hora hubo más gente ayer?_")
        if self._s.public_url:
            text += f"\n\n[Dashboard]({self._s.public_url}) (aquí se edita la zona y la capacidad)"
        return text

    def handle_update(self, update: dict) -> None:
        message = update.get("message") or update.get("edited_message")
        if not message or "text" not in message:
            return
        chat_id = str(message["chat"]["id"])
        if chat_id not in self._s.authorized_chat_ids:
            log_event(logger, logging.WARNING, "chat no autorizado ignorado", chat_id=chat_id)
            return
        try:
            self._dispatch(chat_id, message["text"].strip())
        except Exception:  # noqa: BLE001
            logger.exception("error procesando comando")
            try:
                self._tg.send_message(chat_id, "⚠️ Ocurrió un error procesando tu solicitud.", parse_mode=None)
            except TelegramError:
                pass

    def _dispatch(self, chat_id: str, text: str) -> None:
        if not text.startswith("/"):
            self._tg.send_message(chat_id, "🔎 Consultando los registros…", parse_mode=None)
            self._tg.send_message(chat_id, self._analyst.answer(text), parse_mode=None)
            return
        command = text.split()[0].split("@")[0].lower()
        handlers = {
            "/start": lambda: self._tg.send_message(chat_id, self.help_text()),
            "/ayuda": lambda: self._tg.send_message(chat_id, self.help_text()),
            "/estado": lambda: self._estado(chat_id),
            "/foto": lambda: self._foto(chat_id),
            "/alertas": lambda: self._alertas(chat_id),
            "/ultima_alerta": lambda: self._ultima_alerta(chat_id),
            "/resumen": lambda: self._resumen(chat_id),
            "/historial": lambda: self._historial(chat_id),
            "/zona": lambda: self._zona(chat_id),
        }
        handler = handlers.get(command)
        if handler is None:
            self._tg.send_message(chat_id, "Comando no reconocido. Usa /ayuda.", parse_mode=None)
            return
        handler()

    def _age(self, at: datetime) -> str:
        return humanize_elapsed((datetime.now(timezone.utc) - at).total_seconds())

    def _estado(self, chat_id: str) -> None:
        state, zone = self._occ.get_state(), self._occ.get_zone()
        if state.last_frame_at is None:
            self._tg.send_message(chat_id, "Aún no he recibido fotogramas de la cámara.", parse_mode=None)
            return
        icon = "🔴" if state.alert_active else "🟢"
        self._tg.send_message(
            chat_id,
            f"{icon} *{escape_markdown(zone.name)}*\n"
            f"*Aforo:* {state.current_count} / {zone.max_capacity} ({state.percentage:.1f}%)\n"
            f"*IDs activos:* {format_ids(state.tracker_ids)}\n"
            f"*Alerta activa:* {'sí' if state.alert_active else 'no'}\n"
            f"*Última lectura:* {state.last_frame_at.astimezone(self._tz):%Y-%m-%d %H:%M:%S} ({self._age(state.last_frame_at)})",
        )

    def _foto(self, chat_id: str) -> None:
        found = self._store.get_image(IMG_ANNOTATED)
        if not found:
            self._tg.send_message(chat_id, "Todavía no hay una captura procesada.", parse_mode=None)
            return
        jpeg, at = found
        self._tg.send_photo(chat_id, jpeg, f"📷 Captura tomada {self._age(at)} ({at.astimezone(self._tz):%H:%M:%S})", parse_mode=None)

    def _alertas(self, chat_id: str) -> None:
        alerts = self._store.list_alerts(10)
        if not alerts:
            self._tg.send_message(chat_id, "No hay alertas registradas.", parse_mode=None)
            return
        lines = [f"{a.occurred_at.astimezone(self._tz):%d/%m %H:%M} · {a.count}/{a.max_capacity} ({a.percentage:.0f}%)" for a in alerts]
        self._tg.send_message(chat_id, "🚨 Últimas alertas:\n" + "\n".join(lines) + "\n\nUsa /ultima_alerta para ver la foto más reciente.", parse_mode=None)

    def _ultima_alerta(self, chat_id: str) -> None:
        alerts = self._store.list_alerts(1)
        photo = self._store.get_alert_photo(alerts[0].id) if alerts else None
        if not alerts or photo is None:
            self._tg.send_message(chat_id, "No hay alertas con foto registradas.", parse_mode=None)
            return
        a = alerts[0]
        self._tg.send_photo(chat_id, photo, f"🚨 Alerta {self._age(a.occurred_at)}: {a.count}/{a.max_capacity} ({a.percentage:.1f}%) · IDs {format_ids(a.tracker_ids)}", parse_mode=None)

    def _resumen(self, chat_id: str) -> None:
        day = self._hist.today()
        if day is None:
            self._tg.send_message(chat_id, "Aún no hay datos registrados hoy.", parse_mode=None)
            return
        self._tg.send_message(
            chat_id,
            f"📊 *Resumen de hoy* ({day.fecha})\n*Pico máximo:* {day.pico_conteo} personas\n*Hora pico:* {day.hora_pico}\n"
            f"*Ocupación promedio:* {day.promedio_ocupacion_pct:.1f}%\n*Alertas:* {day.total_alertas}",
        )

    def _historial(self, chat_id: str) -> None:
        days = self._hist.daily_summaries(7)
        if not days:
            self._tg.send_message(chat_id, "Aún no hay historial.", parse_mode=None)
            return
        lines = [f"{d.fecha}: pico {d.pico_conteo} a las {d.hora_pico}, prom. {d.promedio_ocupacion_pct:.0f}%, alertas {d.total_alertas}" for d in days]
        self._tg.send_message(chat_id, "🗓️ Últimos 7 días:\n" + "\n".join(lines), parse_mode=None)

    def _zona(self, chat_id: str) -> None:
        z = self._occ.get_zone()
        extra = f"\nEdítala en el dashboard: {self._s.public_url}" if self._s.public_url else ""
        self._tg.send_message(
            chat_id,
            f"📐 {z.name}\nCapacidad máxima: {z.max_capacity}\nAlerta desde: {z.alert_threshold_pct:.0f}% (normaliza bajo {z.normalize_threshold_pct:.0f}%)\n"
            f"Vértices: {';'.join(f'{x},{y}' for x, y in z.points)}{extra}",
            parse_mode=None,
        )
