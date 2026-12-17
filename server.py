"""FastAPI server bridging the ShaktiSaathi Desk Gemini Live session to a Web UI."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from difflib import SequenceMatcher
import hmac
from ipaddress import ip_address
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
from urllib.parse import urlparse
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import numpy as np
from pydantic import BaseModel
import sounddevice as sd
from websockets.exceptions import ConnectionClosed

from branch_tools import (
    SERVICE_ALIASES,
    SERVICE_ROUTING,
    explain_banking_term,
    generate_handoff_slip,
    get_latest_slip,
)
from safety_guard import get_counters, reset_counters, sanitize_transcript
from voice_kiosk import (
    CHANNELS,
    ECHO_GUARD_TAIL_MS,
    INPUT_CHUNK_FRAMES,
    INPUT_SAMPLE_RATE,
    MODEL,
    OUTPUT_CHUNK_FRAMES,
    OUTPUT_LATENCY,
    OUTPUT_SAMPLE_RATE,
    PREBUFFER_BYTES,
    SYSTEM_INSTRUCTION,
    build_realtime_input_config,
    build_tools,
)

load_dotenv()

logger = logging.getLogger("saralbranch")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _get_idle_timeout_seconds() -> int:
    raw = os.getenv("KIOSK_IDLE_TIMEOUT_SECONDS", "90").strip()
    try:
        val = int(raw)
        return max(15, val)
    except ValueError:
        return 90


def check_kiosk_readiness() -> tuple[bool, str]:
    """Verify GEMINI_API_KEY and an input audio device are available."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "REPLACE_ME":
        logger.warning("Readiness check failed: GEMINI_API_KEY is missing or REPLACE_ME.")
        return (
            False,
            "API key missing: Please set GEMINI_API_KEY in .env. (कृपया .env में GEMINI_API_KEY सेट करें।)",
        )
    try:
        devices = sd.query_devices()
        if isinstance(devices, dict):
            has_input = devices.get("max_input_channels", 0) > 0
        else:
            has_input = any(d.get("max_input_channels", 0) > 0 for d in devices)
        if not has_input:
            logger.warning("Readiness check failed: no input audio device found.")
            return (
                False,
                "No microphone detected. Please connect a microphone. (माइक्रोफ़ोन नहीं मिला।)",
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Readiness check failed querying audio devices: %s", exc)
        return (
            False,
            "Microphone unavailable or permission denied. (माइक्रोफ़ोन उपलब्ध नहीं है या अनुमति नहीं है।)",
        )
    return True, "Ready to start voice session"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Gemini Live model configured: %s", MODEL)
    ok, msg = check_kiosk_readiness()
    if not ok:
        controller.status = "error"
        controller.status_message = msg
    yield


app = FastAPI(title="ShaktiSaathi Desk — SaralBranch Voice", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


NOISE_QUIET_THRESHOLD = 450.0
NOISE_MODERATE_THRESHOLD = 1400.0
USER_ACTIVITY_TIMEOUT_SECONDS = 3.0
RMS_WINDOW_SIZE = max(1, round(INPUT_SAMPLE_RATE / INPUT_CHUNK_FRAMES))
ALLOWED_LANGUAGES = ("Hindi", "Hinglish", "English")


def _get_allowed_origins() -> set[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "")
    return {item.strip().rstrip("/") for item in raw.split(",") if item.strip()}


def _extract_host_port(host_header: str | None) -> int | None:
    if not host_header:
        return None
    if ":" in host_header:
        try:
            return int(host_header.rsplit(":", 1)[1])
        except ValueError:
            return None
    return None


def _is_allowed_origin(origin: str | None, host_header: str | None) -> bool:
    """Validate Origin header against kiosk localhost/127.0.0.1 port and ALLOWED_ORIGINS."""
    if origin is None:
        return True
    cleaned = origin.strip().rstrip("/")
    if not cleaned:
        return False
    if cleaned in _get_allowed_origins():
        return True

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.hostname not in ("localhost", "127.0.0.1"):
        return False

    served_port = _extract_host_port(host_header)
    origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if served_port is not None:
        return origin_port == served_port
    return True


def _verify_admin_token(request: Request) -> None:
    """Require KIOSK_ADMIN_TOKEN if configured in environment."""
    expected = os.getenv("KIOSK_ADMIN_TOKEN", "").strip()
    if not expected:
        return
    provided = request.headers.get("x-admin-token", "").strip()
    if not provided:
        auth = request.headers.get("authorization", "").strip()
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing admin token.")


def _is_local_request(request: Request) -> bool:
    if request.client is None:
        return False
    try:
        return ip_address(request.client.host).is_loopback
    except ValueError:
        return request.client.host.casefold() == "localhost"


@app.middleware("http")
async def origin_guard_middleware(request: Request, call_next):
    if request.method == "POST" and request.url.path.startswith("/api/"):
        origin = request.headers.get("origin")
        if origin is not None and not _is_allowed_origin(origin, request.headers.get("host")):
            return JSONResponse(status_code=403, content={"detail": "Origin not allowed."})
    return await call_next(request)


def classify_noise_level(rms: float) -> str:
    """Classify ambient acoustic RMS energy into branch noise bands."""
    if rms < NOISE_QUIET_THRESHOLD:
        return "Quiet"
    if rms < NOISE_MODERATE_THRESHOLD:
        return "Moderate"
    return "Noisy Branch"


def _normalize_language(language: str) -> str:
    """Normalize and validate a kiosk language against ALLOWED_LANGUAGES."""
    normalized = language.strip().title()
    if normalized not in ALLOWED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language '{language}'. Choose from: {', '.join(ALLOWED_LANGUAGES)}.",
        )
    return normalized


_SERVICE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "dob-name-change": (
        "नाम बदलवाना",
        "नाम बदलना",
        "नाम बदलने",
        "नाम में सुधार",
        "नाम चेंज",
        "naam change",
        "naam badalna",
        "name change",
        "change my name",
        "dob change",
        "date of birth change",
        "जन्म तिथि बदलना",
        "dob-name-change",
    ),
    "address-change": (
        "address change",
        "change address",
        "पता बदलना",
        "पता बदलवाना",
        "address update",
    ),
    "cheque-book": (
        "cheque book",
        "check book",
        "cheque-book",
        "चेक बुक",
        "चेकबुक",
    ),
    "lost-card-or-passbook": (
        "lost card",
        "card lost",
        "lost passbook",
        "खोया कार्ड",
        "खोई पासबुक",
        "गुम कार्ड",
        "कार्ड खो गया",
    ),
    "auto-debit": ("auto debit", "auto-debit", "ऑटो डेबिट", "मैंडेट"),
    "account-opening": (
        "open account",
        "account opening",
        "नया खाता",
        "खाता खोलना",
    ),
    "passbook": ("passbook", "पासबुक"),
    "deposit": ("deposit", "जमा करना", "पैसे जमा"),
    "kyc": ("kyc", "केवाईसी"),
    "loan-enquiry": ("loan", "लोन", "ऋण"),
    "fd-rd": (
        "fixed deposit",
        "recurring deposit",
        "fd",
        "rd",
        "एफडी",
        "आरडी",
    ),
}


def _detect_service(text: str) -> str | None:
    if re.search(
        r"(?:मेरा\s+नाम|mera\s+naam|my\s+name).{1,120}"
        r"(?:से|\bse\b|from).{1,100}"
        r"(?:करवाना|कराना|\bkarwana\b|\bkarana\b)",
        text,
        re.IGNORECASE,
    ):
        return "dob-name-change"
    for service_type, keywords in _SERVICE_KEYWORDS.items():
        for keyword in keywords:
            expression = re.escape(keyword).replace(r"\ ", r"\s+")
            if re.search(rf"(?<!\w){expression}(?!\w)", text, re.IGNORECASE):
                return service_type
    for alias, service_type in SERVICE_ALIASES.items():
        expression = r"[-\s]?".join(re.escape(part) for part in alias.split("-"))
        if re.search(rf"(?<!\w){expression}(?!\w)", text, re.IGNORECASE):
            return service_type
    return None


def _normalize_service_type(service_type: str) -> str | None:
    key = service_type.strip().casefold().replace("_", "-").replace(" ", "-")
    key = SERVICE_ALIASES.get(key, key)
    return key if key in SERVICE_ROUTING else None


def _extract_visitor_name(text: str) -> str | None:
    patterns = (
        r"\b(?:my name is|mera naam|meri naam|naam hai)\s+(.+?)"
        r"(?=\s+(?:hai|hain|hoon|hun|is|and\s+i\s+(?:want|need)|"
        r"i\s+(?:want|need)|mujhe)\b|[,।.!?]|$)",
        r"मेरा\s+नाम\s+(.+?)(?=\s+(?:हैं|है|हूँ|हूं)(?=\s|[,।.!?]|$)|[,।.!?]|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            continue
        name = " ".join(match.group(1).strip(" .,-").split()[:4])
        if not name or name.casefold() in {
            "change karwana",
            "change karna",
            "बदलवाना",
            "बदलना",
        }:
            continue
        return name
    return None


def _is_echo_overlap(visitor_text: str, assistant_text: str) -> bool:
    visitor_tokens = re.findall(r"\w+", visitor_text.casefold())
    assistant_tokens = re.findall(r"\w+", assistant_text.casefold())
    if not visitor_tokens or not assistant_tokens:
        return False

    unmatched_assistant_tokens = assistant_tokens.copy()
    matched_tokens = 0
    for visitor_token in visitor_tokens:
        if not unmatched_assistant_tokens:
            break
        best_index, best_similarity = max(
            (
                (index, SequenceMatcher(None, visitor_token, assistant_token).ratio())
                for index, assistant_token in enumerate(unmatched_assistant_tokens)
            ),
            key=lambda match: match[1],
        )
        if best_similarity >= 0.78:
            matched_tokens += 1
            unmatched_assistant_tokens.pop(best_index)
    return matched_tokens / len(visitor_tokens) > 0.6


def _last_sentence(text: str) -> str:
    sentences = [sentence.strip() for sentence in re.split(r"[.!?।]+", text) if sentence.strip()]
    return sentences[-1] if sentences else text.strip()


class StartRequest(BaseModel):
    language: str | None = None


class LanguageRequest(BaseModel):
    language: str


class ConnectionManager:
    """Tracks connected WebSocket clients and broadcasts JSON events."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)

    async def broadcast(self, event: dict[str, Any]) -> None:
        payload = json.dumps(event, ensure_ascii=False)
        async with self._lock:
            targets = list(self._connections)
        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_text(payload)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._connections.discard(ws)


manager = ConnectionManager()


class KioskSessionController:
    """Manages lifecycle of the background Gemini Live voice session."""

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._lock = asyncio.Lock()
        self.status: str = "idle"
        self.status_message: str = "Ready to start voice session"
        self.language: str = "Hinglish"
        self.session_id: str = uuid.uuid4().hex[:12]
        self.latest_slip: dict[str, Any] | None = get_latest_slip(self.session_id)
        self.pii_blocked_count: int = 0
        self.rms: float = 0.0
        self.noise_level: str = "Quiet"
        self.latency_ms: int | None = None
        self.time_to_first_audio_ms: int | None = None
        self.time_to_end_of_speech_ms: int | None = None
        self._active_session: genai.live.AsyncSession | None = None
        self._send_lock: asyncio.Lock | None = None
        self._pending_system_notes: dict[str, str] = {}
        self._noisy_mode = False
        self._session_resumption_handle: str | None = None
        self._has_connected_session = False
        self.visitor_name: str | None = None
        self.requested_service: str | None = None
        self.issue_summary: str | None = None
        self._last_slip_signature: tuple[str, str, str] | None = None
        self._last_slip_at: float | None = None
        self._events: deque[dict[str, Any]] = deque(maxlen=50)
        self._events_lock = threading.Lock()

    def record_event(self, event_type: str, **details: Any) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": self.session_id,
            "event": event_type,
            **details,
        }
        with self._events_lock:
            self._events.append(event)

    def last_events(self) -> list[dict[str, Any]]:
        with self._events_lock:
            return list(self._events)

    def telemetry_payload(self) -> dict[str, Any]:
        counters = get_counters()
        return {
            "type": "telemetry",
            "model_name": MODEL,
            "latency_ms": self.latency_ms,
            "time_to_first_audio_ms": self.time_to_first_audio_ms,
            "time_to_end_of_speech_ms": self.time_to_end_of_speech_ms,
            "noise_level": self.noise_level,
            "rms": round(self.rms, 1),
            "pii_masked": counters["pii_masked"],
            "scam_alerts": counters["scam_alerts"],
            "language": self.language,
        }

    async def broadcast_telemetry(self) -> None:
        await manager.broadcast(self.telemetry_payload())

    async def set_language(self, language: str) -> dict[str, Any]:
        normalized = _normalize_language(language)
        self.language = normalized
        update_pending = self.status == "active"
        if update_pending:
            self._queue_system_note(
                "language",
                f"[SYSTEM NOTE: The selected visitor language is now {self.language}. "
                "Continue in that language unless the visitor clearly switches to Hindi, "
                "Hinglish, or English. Do not speak this note aloud.]",
            )

        await self.broadcast_telemetry()
        if self.status == "active":
            await self._set_status(
                "active",
                f"Listening in {self.language} — OTP Shield Active",
            )
        return {
            "ok": True,
            "language": self.language,
            "live_updated": False,
            "update_pending": update_pending,
        }

    def _queue_system_note(self, category: str, text: str) -> None:
        self._pending_system_notes[category] = text
        self.record_event("system_note_queued", category=category)

    async def _set_status(self, status: str, message: str) -> None:
        self.status = status
        self.status_message = message
        await manager.broadcast(
            {
                "type": "status",
                "status": status,
                "message": message,
                "language": self.language,
                "session_id": self.session_id,
                "idle_timeout_seconds": _get_idle_timeout_seconds(),
                "pii_blocked_count": self.pii_blocked_count,
            }
        )

    async def start(self, language: str | None = None) -> dict[str, Any]:
        if language is not None:
            normalized = _normalize_language(language)
        else:
            normalized = None
        async with self._lock:
            if normalized is not None:
                self.language = normalized
            ok, msg = check_kiosk_readiness()
            if not ok:
                await self._set_status("error", msg)
                return {
                    "ok": False,
                    "status": "error",
                    "message": msg,
                }
            if self._task and not self._task.done():
                return {
                    "ok": True,
                    "status": self.status,
                    "message": "Session is already running.",
                }
            self._stop_event = asyncio.Event()
            self._task = asyncio.create_task(self._run_loop())
            return {
                "ok": True,
                "status": "connecting",
                "message": "Starting ShaktiSaathi Desk session...",
            }

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            self._stop_event.set()
            task = self._task
            if task and not task.done():
                await self._set_status("stopping", "Stopping voice session...")
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            self._task = None
            await self._set_status("idle", "Session stopped. Ready when you are.")
            return {
                "ok": True,
                "status": "idle",
                "message": "Session stopped.",
            }

    async def reset_visitor(self) -> dict[str, Any]:
        """Stop active session, reset safety counters, and start a fresh visitor session_id."""
        await self.stop()
        async with self._lock:
            reset_counters()
            self.pii_blocked_count = 0
            self.latest_slip = None
            self.latency_ms = None
            self.time_to_first_audio_ms = None
            self.time_to_end_of_speech_ms = None
            self.session_id = uuid.uuid4().hex[:12]
            self.visitor_name = None
            self.requested_service = None
            self.issue_summary = None
            self._last_slip_signature = None
            self._last_slip_at = None
            self._session_resumption_handle = None
            self._has_connected_session = False
            self._pending_system_notes.clear()
            with self._events_lock:
                self._events.clear()
            self.record_event("visitor_reset")
        await manager.broadcast(
            {
                "type": "visitor_reset",
                "session_id": self.session_id,
                "language": self.language,
            }
        )
        await self.broadcast_telemetry()
        await self._set_status("idle", "Ready for next visitor (नए ग्राहक के लिए तैयार)")
        return {"ok": True, "session_id": self.session_id}

    def remember_visitor_details(
        self,
        transcript: str,
        *,
        extract_name: bool = True,
    ) -> dict[str, str] | None:
        updated = False
        name = _extract_visitor_name(transcript) if extract_name else None
        if name and name != self.visitor_name:
            self.visitor_name = name
            updated = True

        service_type = _detect_service(transcript)
        if service_type and service_type != self.requested_service:
            self.requested_service = service_type
            description = SERVICE_ROUTING[service_type]["description"]
            self.issue_summary = description.get(self.language) or description["English"]
            updated = True

        if not updated or not self.visitor_name:
            return None
        return {
            "visitor_name": self.visitor_name,
            "service_type": self.requested_service or "",
            "issue_summary": self.issue_summary or "",
        }

    async def create_slip(
        self,
        visitor_name: str | None = None,
        service_type: str | None = None,
        issue_summary: str | None = None,
        source: str = "manual",
    ) -> dict[str, Any]:
        name = (visitor_name or self.visitor_name or "").strip()
        requested = (service_type or self.requested_service or "").strip()
        key = _normalize_service_type(requested)
        if not name or key is None:
            raise ValueError("A detected visitor name and supported service are required.")

        signature = (self.session_id, name.casefold(), key)
        now = time.monotonic()
        if (
            self._last_slip_signature == signature
            and self._last_slip_at is not None
            and now - self._last_slip_at < 30
            and self.latest_slip is not None
        ):
            self.record_event(
                "slip_deduplicated",
                source=source,
                service_type=key,
            )
            return self.latest_slip

        summary = issue_summary or self.issue_summary or SERVICE_ROUTING[key]["description"].get(
            self.language,
            SERVICE_ROUTING[key]["description"]["English"],
        )
        result = generate_handoff_slip(
            visitor_name=name,
            service_type=key,
            issue_summary=summary,
            language=self.language,
            session_id=self.session_id,
        )
        slip = json.loads(result)
        self.latest_slip = slip
        self._last_slip_signature = signature
        self._last_slip_at = now
        self.record_event(
            "slip_created",
            source=source,
            token=slip["token"],
            service_type=key,
        )
        await manager.broadcast({"type": "handoff_slip", "data": slip})
        return slip

    def _build_config(self) -> types.LiveConnectConfig:
        instruction = SYSTEM_INSTRUCTION
        if self.language:
            instruction = (
                f"{SYSTEM_INSTRUCTION}\n"
                f"LANGUAGE OVERRIDE: Greet and reply in {self.language} unless the visitor "
                "clearly switches to another supported language. Do not default to Hindi "
                "when English is selected."
            )
        if self._noisy_mode:
            instruction += (
                "\nNOISY BRANCH: Speak slightly louder and more clearly, and keep replies "
                "to one short sentence."
            )
        if self._has_connected_session:
            summary_parts = [
                f"Preferred language: {self.language}.",
                f"Visitor name: {self.visitor_name}." if self.visitor_name else "",
                (
                    f"Requested service: {self.requested_service}."
                    if self.requested_service
                    else ""
                ),
            ]
            summary = " ".join(part for part in summary_parts if part)
            instruction += (
                "\nCONTINUING VISITOR SESSION: "
                f"{summary} Do not greet the visitor again; continue from this context."
            )
        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Aoede")
                )
            ),
            system_instruction=types.Content(
                parts=[types.Part.from_text(text=instruction)]
            ),
            tools=build_tools(),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            realtime_input_config=build_realtime_input_config(),
            proactivity=types.ProactivityConfig(proactive_audio=True),
            session_resumption=types.SessionResumptionConfig(
                handle=self._session_resumption_handle
            ),
        )

    async def _run_loop(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "REPLACE_ME":
            await self._set_status(
                "error",
                "GEMINI_API_KEY is missing or still set to REPLACE_ME in .env.",
            )
            return

        client = genai.Client(
            api_key=api_key,
            http_options={"api_version": "v1beta"},
        )
        api_failures = 0
        try:
            while not self._stop_event.is_set():
                try:
                    await self._set_status(
                        "connecting",
                        f"Connecting to {MODEL} (Aoede voice)...",
                    )
                    started = time.monotonic()
                    await self._run_single_session(client, self._build_config())
                except genai_errors.APIError as exc:
                    # e.g. WebSocket 1007 from Gemini Live. Recover automatically a few
                    # times in a row instead of ending the visitor's session.
                    if self._stop_event.is_set():
                        break
                    if self.visitor_name and self.requested_service:
                        await self.create_slip(source="api_error_fallback")
                    self.record_event(
                        "api_error",
                        code=getattr(exc, "code", None),
                    )
                    if time.monotonic() - started > 30:
                        api_failures = 0
                    api_failures += 1
                    logger.warning("Gemini API error (%s/3): %s", api_failures, exc)
                    if api_failures >= 3:
                        raise
                    await self._set_status(
                        "connecting",
                        "Voice service hiccup. Reconnecting… (वॉइस सेवा में रुकावट, पुनः जुड़ रहा है…)",
                    )
                    await asyncio.sleep(1)
                except ConnectionClosed:
                    if self._stop_event.is_set():
                        break
                    if self.visitor_name and self.requested_service:
                        await self.create_slip(source="connection_fallback")
                    self.record_event("websocket_closed")
                    logger.warning("Gemini Live WebSocket closed; reconnecting...")
                    await self._set_status(
                        "connecting",
                        "Connection lost. Reconnecting… (कनेक्शन टूट गया, पुनः जुड़ रहा है…)",
                    )
                    await asyncio.sleep(1)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Voice session error: %s", exc)
            err_lower = str(exc).lower()
            if not isinstance(exc, genai_errors.APIError) and any(
                k in err_lower
                for k in ("portaudio", "microphone", "input device", "sounddevice")
            ):
                friendly = (
                    "Microphone unavailable or blocked. Please check microphone permissions. "
                    "(माइक्रोफ़ोन उपलब्ध नहीं है या अनुमति बंद है।)"
                )
            else:
                friendly = (
                    "Gemini voice connection failed. Please check internet/API key and try again. "
                    "(वॉइस सेवा से जुड़ने में समस्या आई। कृपया पुनः प्रयास करें।)"
                )
            await self._set_status("error", friendly)

    async def _run_single_session(
        self,
        client: genai.Client,
        config: types.LiveConnectConfig,
    ) -> None:
        audio_buffer = bytearray()
        buffer_lock = threading.Lock()
        is_buffering = True
        model_audio_receiving = False
        playback_active = False
        playback_tail_until = 0.0
        assistant_echo_reference = ""
        assistant_echo_at: float | None = None
        assistant_echo_lock = threading.Lock()
        rms_window: deque[float] = deque(maxlen=RMS_WINDOW_SIZE)
        rms_lock = threading.Lock()
        pending_noise_level: str | None = None
        last_user_audio_ts: float | None = None
        awaiting_first_audio = False
        pause_mic_for_tool = False
        model_busy = False  # True from the model's first output until its turn ends
        tool_response_sent = False
        pause_started: float | None = None
        session_refresh = asyncio.Event()
        session_has_activity = False
        activity_lock = threading.Lock()
        user_turn_started_ts: float | None = None
        last_user_activity_ts: float | None = None

        mic_queue: asyncio.Queue[tuple[bytes, bool]] = asyncio.Queue(maxsize=50)
        loop = asyncio.get_running_loop()

        def remember_assistant_speech(text: str | None = None) -> None:
            nonlocal assistant_echo_reference, assistant_echo_at
            with assistant_echo_lock:
                if text:
                    assistant_echo_reference = _last_sentence(text)
                assistant_echo_at = time.monotonic()

        def is_recent_assistant_echo(text: str) -> bool:
            with assistant_echo_lock:
                reference = assistant_echo_reference
                spoken_at = assistant_echo_at
            return (
                spoken_at is not None
                and time.monotonic() - spoken_at <= 3.0
                and _is_echo_overlap(text, reference)
            )

        def mark_user_activity(started_at: float | None = None) -> None:
            nonlocal session_has_activity, user_turn_started_ts, last_user_activity_ts
            with activity_lock:
                if not session_has_activity:
                    user_turn_started_ts = started_at or time.monotonic()
                session_has_activity = True
                last_user_activity_ts = time.monotonic()

        def clear_user_activity() -> None:
            nonlocal session_has_activity, user_turn_started_ts, last_user_activity_ts
            with activity_lock:
                session_has_activity = False
                user_turn_started_ts = None
                last_user_activity_ts = None

        def user_activity_active() -> bool:
            nonlocal session_has_activity, user_turn_started_ts, last_user_activity_ts
            with activity_lock:
                if (
                    session_has_activity
                    and last_user_activity_ts is not None
                    and time.monotonic() - last_user_activity_ts
                    > USER_ACTIVITY_TIMEOUT_SECONDS
                ):
                    session_has_activity = False
                    user_turn_started_ts = None
                    last_user_activity_ts = None
                return session_has_activity

        def user_turn_started() -> float | None:
            with activity_lock:
                return user_turn_started_ts

        def assistant_audio_guard_active() -> bool:
            now = time.monotonic()
            with buffer_lock:
                return (
                    model_audio_receiving
                    or bool(audio_buffer)
                    or playback_active
                    or now < playback_tail_until
                )

        def out_callback(outdata, frames, time_info, status):
            nonlocal is_buffering, playback_active, playback_tail_until
            needed_bytes = frames * 2
            with buffer_lock:
                if is_buffering:
                    if len(audio_buffer) >= PREBUFFER_BYTES:
                        is_buffering = False
                    else:
                        outdata.fill(0)
                        return

                if len(audio_buffer) >= needed_bytes:
                    chunk = bytes(audio_buffer[:needed_bytes])
                    del audio_buffer[:needed_bytes]
                    playback_active = True
                elif len(audio_buffer) > 0:
                    chunk = bytes(audio_buffer) + b"\x00" * (
                        needed_bytes - len(audio_buffer)
                    )
                    audio_buffer.clear()
                    is_buffering = True
                    playback_active = True
                else:
                    chunk = b"\x00" * needed_bytes
                    is_buffering = True
                    if playback_active:
                        playback_tail_until = (
                            time.monotonic() + ECHO_GUARD_TAIL_MS / 1000
                        )
                    playback_active = False

            outdata[:] = np.frombuffer(chunk, dtype=np.int16).reshape(-1, 1)
            if playback_active:
                remember_assistant_speech()

        def in_callback(indata, frames, time_info, status):
            nonlocal pending_noise_level
            if (
                assistant_audio_guard_active()
                or model_busy
                or pause_mic_for_tool
            ):
                return

            # Compute rolling ~1s RMS energy of incoming 16 kHz audio frames
            frame_rms = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2)))
            with rms_lock:
                background_rms = (
                    sum(rms_window) / len(rms_window) if rms_window else 0.0
                )
                rms_window.append(frame_rms)
                avg_rms = sum(rms_window) / len(rms_window)
            self.rms = avg_rms
            level = classify_noise_level(avg_rms)
            if level != self.noise_level:
                self.noise_level = level
                pending_noise_level = level

            if (
                assistant_audio_guard_active()
                or model_busy
                or pause_mic_for_tool
            ):
                return
            pcm_bytes = indata.tobytes()
            is_speech = frame_rms > max(
                NOISE_QUIET_THRESHOLD,
                background_rms * 1.3,
            )
            if is_speech:
                mark_user_activity()
            if not mic_queue.full():
                loop.call_soon_threadsafe(
                    mic_queue.put_nowait,
                    (pcm_bytes, is_speech),
                )

        async with client.aio.live.connect(model=MODEL, config=config) as session:
            self._has_connected_session = True
            self.record_event("session_connected", model=MODEL)
            send_lock = asyncio.Lock()
            self._active_session = session
            self._send_lock = send_lock

            await self._set_status(
                "active",
                f"Listening in {self.language} — OTP Shield Active",
            )
            await self.broadcast_telemetry()

            visitor_turn_buffer = ""
            assistant_turn_buffer = ""
            visitor_turn_alerted = False
            assistant_turn_alerted = False
            slip_tool_called_this_turn = False

            async def flush_transcript(
                speaker: str,
                raw_text: str,
                turn_complete: bool,
                already_alerted: bool,
            ) -> bool:
                nonlocal visitor_turn_buffer, visitor_turn_alerted
                if not raw_text.strip():
                    return already_alerted
                if speaker == "visitor" and is_recent_assistant_echo(raw_text):
                    logger.info("Dropped echo transcript: %s", raw_text)
                    self.record_event("echo_transcript_dropped")
                    visitor_turn_buffer = ""
                    visitor_turn_alerted = False
                    return False
                visitor_details = self.remember_visitor_details(
                    raw_text,
                    extract_name=speaker == "visitor",
                )
                if visitor_details:
                    await manager.broadcast(
                        {"type": "visitor_details", **visitor_details}
                    )
                masked_text, alert_triggered, warning = sanitize_transcript(
                    raw_text,
                    count_events=not already_alerted,
                )
                if alert_triggered and not already_alerted:
                    counters = get_counters()
                    self.pii_blocked_count = counters["scam_alerts"]
                    await manager.broadcast(
                        {
                            "type": "safety_alert",
                            "speaker": speaker,
                            "warning": warning,
                            "masked_text": masked_text,
                            "pii_blocked_count": self.pii_blocked_count,
                            "pii_masked": counters["pii_masked"],
                            "scam_alerts": counters["scam_alerts"],
                        }
                    )
                    await self.broadcast_telemetry()
                    already_alerted = True
                await manager.broadcast(
                    {
                        "type": "transcript",
                        "speaker": speaker,
                        "text": masked_text,
                        "masked": alert_triggered,
                        "turn_complete": turn_complete,
                    }
                )
                return already_alerted

            async def maybe_create_fallback_slip(*, force: bool) -> None:
                nonlocal slip_tool_called_this_turn
                if (
                    slip_tool_called_this_turn
                    or not self.visitor_name
                    or not self.requested_service
                ):
                    return
                assistant_mentioned_slip = re.search(
                    r"\bslip\b|स्लिप", assistant_turn_buffer, re.IGNORECASE
                )
                if not force and not assistant_mentioned_slip:
                    return
                slip = await self.create_slip(source="fallback")
                slip_tool_called_this_turn = True
                logger.info(
                    "Fallback slip result: token=%s service=%s",
                    slip["token"],
                    slip["service_type"],
                )

            def model_is_idle() -> bool:
                return (
                    not model_busy
                    and not pause_mic_for_tool
                    and not assistant_audio_guard_active()
                    and not user_activity_active()
                )

            async def send_pending_system_note() -> None:
                if not self._pending_system_notes or not model_is_idle():
                    return
                category, note = next(iter(self._pending_system_notes.items()))
                async with send_lock:
                    if not model_is_idle():
                        return
                    await session.send_client_content(
                        turns=types.Content(
                            role="user",
                            parts=[types.Part.from_text(text=note)],
                        ),
                        turn_complete=False,
                    )
                if self._pending_system_notes.get(category) == note:
                    self._pending_system_notes.pop(category)
                self.record_event("client_content_note_sent", category=category)
                logger.info("Live context note sent while idle: category=%s", category)

            async def telemetry_loop() -> None:
                nonlocal pending_noise_level, pause_mic_for_tool, model_busy
                while not self._stop_event.is_set() and not session_refresh.is_set():
                    if (
                        (pause_mic_for_tool or model_busy)
                        and pause_started is not None
                        and time.monotonic() - pause_started > 20
                    ):
                        await maybe_create_fallback_slip(force=True)
                        if pause_mic_for_tool:
                            logger.error(
                                "EVENT tool-turn watchdog expired; reconnecting without sending mic audio"
                            )
                            session_refresh.set()
                            if not mic_queue.full():
                                mic_queue.put_nowait((b"", False))
                            return
                        model_busy = False
                        clear_user_activity()
                    if pending_noise_level is not None:
                        new_level = pending_noise_level
                        pending_noise_level = None
                        await self.broadcast_telemetry()
                        noisy_mode = new_level == "Noisy Branch"
                        if noisy_mode != self._noisy_mode:
                            self._noisy_mode = noisy_mode
                            noise_instruction = (
                                "The branch is noisy. Speak slightly louder and more clearly, "
                                "and keep replies to one short sentence."
                                if noisy_mode
                                else "The branch is quiet. Use a normal clear speaking volume."
                            )
                            self._queue_system_note(
                                "noise",
                                f"[SYSTEM NOTE: {noise_instruction} Do not speak this note aloud.]",
                            )
                    else:
                        await self.broadcast_telemetry()
                    await send_pending_system_note()
                    await asyncio.sleep(1.0)

            async def send_mic() -> None:
                nonlocal last_user_audio_ts, awaiting_first_audio
                while not self._stop_event.is_set() and not session_refresh.is_set():
                    pcm_bytes, is_speech = await mic_queue.get()
                    if session_refresh.is_set():
                        return
                    if (
                        not pcm_bytes
                        or pause_mic_for_tool
                        or model_busy
                        or assistant_audio_guard_active()
                    ):
                        continue
                    if is_speech:
                        last_user_audio_ts = time.monotonic()
                        awaiting_first_audio = True
                    async with send_lock:
                        if (
                            pause_mic_for_tool
                            or model_busy
                            or assistant_audio_guard_active()
                        ):
                            continue
                        await session.send_realtime_input(
                            audio=types.Blob(
                                data=pcm_bytes,
                                mime_type="audio/pcm;rate=16000",
                            )
                        )
                    await asyncio.sleep(0)

            async def receive_audio() -> None:
                nonlocal is_buffering, model_audio_receiving, awaiting_first_audio
                nonlocal pause_mic_for_tool, model_busy, tool_response_sent, pause_started
                nonlocal visitor_turn_buffer, assistant_turn_buffer
                nonlocal visitor_turn_alerted, assistant_turn_alerted
                nonlocal slip_tool_called_this_turn

                while not self._stop_event.is_set() and not session_refresh.is_set():
                    async for response in session.receive():
                        server_content = response.server_content
                        resumption_update = getattr(
                            response, "session_resumption_update", None
                        )
                        if resumption_update is not None:
                            self._session_resumption_handle = (
                                resumption_update.new_handle
                                if resumption_update.resumable is not False
                                else None
                            )
                            self.record_event(
                                "session_resumption_update",
                                resumable=bool(resumption_update.resumable),
                                handle_available=bool(self._session_resumption_handle),
                            )
                        turn_complete_received = bool(
                            server_content and server_content.turn_complete
                        )
                        interrupted_received = bool(
                            server_content and server_content.interrupted
                        )
                        slip_tool_requested = bool(
                            response.tool_call
                            and any(
                                fc.name == "generate_handoff_slip"
                                for fc in response.tool_call.function_calls
                            )
                        )
                        go_away_received = getattr(response, "go_away", None) is not None
                        if go_away_received:
                            self.record_event("go_away")
                            logger.warning("EVENT go_away from Gemini: %s", response.go_away)
                            session_refresh.set()
                            if not mic_queue.full():
                                mic_queue.put_nowait((b"", False))
                        if server_content and server_content.interrupted:
                            self.record_event("interrupted")
                            logger.info("EVENT interrupted (model reply was cut off)")
                        if server_content and server_content.turn_complete:
                            self.record_event(
                                "turn_complete",
                                tool_pending=pause_mic_for_tool,
                                model_busy=model_busy,
                            )
                            logger.info(
                                "EVENT turn_complete (tool_pending=%s, model_busy=%s)",
                                pause_mic_for_tool,
                                model_busy,
                            )
                        if response.tool_call:
                            self.record_event("tool_call")
                            logger.info("EVENT tool_call received")
                            pause_mic_for_tool = True
                            tool_response_sent = False
                            pause_started = time.monotonic()
                            while not mic_queue.empty():
                                try:
                                    mic_queue.get_nowait()
                                except asyncio.QueueEmpty:
                                    break
                        voice_activity = getattr(response, "voice_activity", None)
                        voice_activity_type = getattr(
                            voice_activity,
                            "voice_activity_type",
                            None,
                        )
                        vad_signal = getattr(
                            getattr(response, "voice_activity_detection_signal", None),
                            "vad_signal_type",
                            None,
                        )
                        if (
                            voice_activity_type
                            == types.VoiceActivityType.ACTIVITY_END
                            or vad_signal == types.VadSignalType.VAD_SIGNAL_TYPE_EOS
                        ):
                            if not model_busy:
                                model_busy = True
                                pause_started = time.monotonic()
                            while not mic_queue.empty():
                                try:
                                    mic_queue.get_nowait()
                                except asyncio.QueueEmpty:
                                    break
                            async with send_lock:
                                pass
                            self.record_event("visitor_voice_activity_end")
                        if server_content:
                            if server_content.interrupted:
                                with buffer_lock:
                                    audio_buffer.clear()
                                    is_buffering = True
                                    model_audio_receiving = False
                                if not pause_mic_for_tool:
                                    model_busy = False
                                    tool_response_sent = False
                                    clear_user_activity()

                            if (
                                server_content.output_transcription
                                and server_content.output_transcription.text
                            ):
                                assistant_turn_buffer += (
                                    server_content.output_transcription.text
                                )
                                remember_assistant_speech(assistant_turn_buffer)
                                if not model_busy:
                                    model_busy = True
                                    pause_started = time.monotonic()
                                assistant_turn_alerted = await flush_transcript(
                                    speaker="assistant",
                                    raw_text=assistant_turn_buffer,
                                    turn_complete=False,
                                    already_alerted=assistant_turn_alerted,
                                )
                                if (
                                    not slip_tool_requested
                                    and re.search(
                                        r"\bslip\b|स्लिप",
                                        assistant_turn_buffer,
                                        re.IGNORECASE,
                                    )
                                ):
                                    await maybe_create_fallback_slip(force=False)

                            if (
                                server_content.input_transcription
                                and server_content.input_transcription.text
                            ):
                                visitor_turn_buffer += (
                                    server_content.input_transcription.text
                                )
                                visitor_turn_alerted = await flush_transcript(
                                    speaker="visitor",
                                    raw_text=visitor_turn_buffer,
                                    turn_complete=False,
                                    already_alerted=visitor_turn_alerted,
                                )

                            if interrupted_received and not slip_tool_requested:
                                await maybe_create_fallback_slip(force=True)

                            if server_content.model_turn:
                                for part in server_content.model_turn.parts:
                                    if part.inline_data and part.inline_data.data:
                                        if not model_busy:
                                            model_busy = True
                                            pause_started = time.monotonic()
                                        if awaiting_first_audio and last_user_audio_ts is not None:
                                            audio_started_at = time.monotonic()
                                            turn_started_at = user_turn_started()
                                            if turn_started_at is not None:
                                                self.time_to_first_audio_ms = max(
                                                    0,
                                                    int(
                                                        round(
                                                            (audio_started_at - turn_started_at)
                                                            * 1000
                                                        )
                                                    ),
                                                )
                                            self.time_to_end_of_speech_ms = max(
                                                0,
                                                int(
                                                    round(
                                                        (audio_started_at - last_user_audio_ts)
                                                        * 1000
                                                    )
                                                ),
                                            )
                                            self.latency_ms = self.time_to_first_audio_ms
                                            awaiting_first_audio = False
                                            await self.broadcast_telemetry()
                                        with buffer_lock:
                                            model_audio_receiving = True
                                            audio_buffer.extend(part.inline_data.data)
                                        while not mic_queue.empty():
                                            try:
                                                mic_queue.get_nowait()
                                            except asyncio.QueueEmpty:
                                                break

                            if server_content.turn_complete:
                                with buffer_lock:
                                    model_audio_receiving = False
                                if visitor_turn_buffer.strip():
                                    await flush_transcript(
                                        speaker="visitor",
                                        raw_text=visitor_turn_buffer,
                                        turn_complete=True,
                                        already_alerted=visitor_turn_alerted,
                                    )
                                if assistant_turn_buffer.strip():
                                    await flush_transcript(
                                        speaker="assistant",
                                        raw_text=assistant_turn_buffer,
                                        turn_complete=True,
                                        already_alerted=assistant_turn_alerted,
                                    )
                                if not slip_tool_requested:
                                    await maybe_create_fallback_slip(force=True)
                                visitor_turn_buffer = ""
                                assistant_turn_buffer = ""
                                visitor_turn_alerted = False
                                assistant_turn_alerted = False
                                awaiting_first_audio = True
                                # A turn_complete that arrives before our tool response is
                                # sent belongs to the tool-calling turn: keep the mic closed.
                                if not pause_mic_for_tool or tool_response_sent:
                                    while not mic_queue.empty():
                                        try:
                                            mic_queue.get_nowait()
                                        except asyncio.QueueEmpty:
                                            break
                                    pause_mic_for_tool = False
                                    model_busy = False
                                    tool_response_sent = False
                                    clear_user_activity()

                        if response.tool_call:
                            function_responses: list[types.FunctionResponse] = []
                            for fc in response.tool_call.function_calls:
                                args = dict(fc.args or {})
                                logger.info(
                                    "Tool call from model: %s argument_keys=%s",
                                    fc.name,
                                    sorted(args),
                                )
                                self.record_event("tool_call_processed", tool_name=fc.name)
                                if fc.name == "explain_banking_term":
                                    result = explain_banking_term(**args)
                                elif fc.name == "generate_handoff_slip":
                                    slip_tool_result: dict[str, Any] | None = None
                                    try:
                                        requested_name = str(
                                            args.get("visitor_name") or self.visitor_name or ""
                                        ).strip()
                                        requested_service = str(
                                            args.get("service_type")
                                            or self.requested_service
                                            or ""
                                        ).strip()
                                        normalized_service = _normalize_service_type(
                                            requested_service
                                        )
                                        if requested_name:
                                            self.visitor_name = requested_name
                                        if normalized_service:
                                            self.requested_service = normalized_service
                                        issue_summary = str(
                                            args.get("issue_summary")
                                            or self.issue_summary
                                            or ""
                                        )
                                        slip_dict = await self.create_slip(
                                            visitor_name=requested_name,
                                            service_type=requested_service,
                                            issue_summary=issue_summary,
                                            source="model_tool",
                                        )
                                        slip_tool_result = slip_dict
                                        result = json.dumps(slip_dict, ensure_ascii=False)
                                        slip_tool_called_this_turn = True
                                    except Exception as tool_exc:  # noqa: BLE001
                                        logger.exception("generate_handoff_slip failed")
                                        result = f"ERROR: could not create slip ({tool_exc})"
                                    if slip_tool_result is not None:
                                        logger.info(
                                            "Slip tool result: token=%s service=%s",
                                            slip_tool_result["token"],
                                            slip_tool_result["service_type"],
                                        )
                                    else:
                                        logger.info("Slip tool result: failed")
                                else:
                                    result = "OK"

                                function_responses.append(
                                    types.FunctionResponse(
                                        id=fc.id,
                                        name=fc.name,
                                        response={"result": result},
                                    )
                                )
                            async with send_lock:
                                await session.send_tool_response(
                                    function_responses=function_responses
                                )
                            tool_response_sent = True
                        if go_away_received and not slip_tool_called_this_turn:
                            await maybe_create_fallback_slip(force=True)
                        if turn_complete_received and not slip_tool_called_this_turn:
                            await maybe_create_fallback_slip(force=True)
                        if turn_complete_received:
                            slip_tool_called_this_turn = False
                        elif interrupted_received:
                            slip_tool_called_this_turn = False
                        await send_pending_system_note()

            try:
                with (
                    sd.InputStream(
                        samplerate=INPUT_SAMPLE_RATE,
                        channels=CHANNELS,
                        dtype="int16",
                        blocksize=INPUT_CHUNK_FRAMES,
                        callback=in_callback,
                    ),
                    sd.OutputStream(
                        samplerate=OUTPUT_SAMPLE_RATE,
                        channels=CHANNELS,
                        dtype="int16",
                        blocksize=OUTPUT_CHUNK_FRAMES,
                        latency=OUTPUT_LATENCY,
                        callback=out_callback,
                    ),
                ):
                    workers = [
                        asyncio.create_task(send_mic()),
                        asyncio.create_task(receive_audio()),
                        asyncio.create_task(telemetry_loop()),
                    ]
                    _, pending = await asyncio.wait(
                        workers,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for worker in pending:
                        worker.cancel()
                    results = await asyncio.gather(*workers, return_exceptions=True)
                    for result in results:
                        if isinstance(result, BaseException) and not isinstance(
                            result, asyncio.CancelledError
                        ):
                            raise result
            finally:
                self._active_session = None
                self._send_lock = None


controller = KioskSessionController()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/start")
async def api_start(request: Request, payload: StartRequest | None = None) -> dict[str, Any]:
    _verify_admin_token(request)
    language = payload.language if payload else None
    return await controller.start(language=language)


@app.post("/api/stop")
async def api_stop(request: Request) -> dict[str, Any]:
    _verify_admin_token(request)
    return await controller.stop()


@app.post("/api/reset")
async def api_reset() -> dict[str, Any]:
    return await controller.reset_visitor()


@app.post("/api/slip")
async def api_create_slip() -> dict[str, Any]:
    if not controller.visitor_name or not controller.requested_service:
        raise HTTPException(
            status_code=400,
            detail="Please say your name and requested service before creating a slip.",
        )
    try:
        slip = await controller.create_slip()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "slip": slip}


@app.post("/api/language")
async def api_language(payload: LanguageRequest) -> dict[str, Any]:
    return await controller.set_language(payload.language)


@app.get("/api/slips/latest")
async def api_latest_slip(session_id: str | None = None) -> dict[str, Any]:
    target_session = (session_id or controller.session_id).strip()
    slip = get_latest_slip(target_session)
    return {"ok": True, "session_id": target_session, "slip": slip}


@app.get("/api/debug/last-events")
async def api_debug_last_events(request: Request) -> dict[str, Any]:
    if not _is_local_request(request):
        raise HTTPException(
            status_code=403,
            detail="Debug events are available only from localhost.",
        )
    _verify_admin_token(request)
    return {
        "ok": True,
        "session_id": controller.session_id,
        "events": controller.last_events(),
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    origin = websocket.headers.get("origin")
    if origin is not None and not _is_allowed_origin(origin, websocket.headers.get("host")):
        await websocket.close(code=1008)
        return
    await manager.connect(websocket)
    try:
        await websocket.send_text(
            json.dumps(
                {
                    "type": "status",
                    "status": controller.status,
                    "message": controller.status_message,
                    "language": controller.language,
                    "session_id": controller.session_id,
                    "idle_timeout_seconds": _get_idle_timeout_seconds(),
                    "pii_blocked_count": controller.pii_blocked_count,
                },
                ensure_ascii=False,
            )
        )
        await websocket.send_text(
            json.dumps(controller.telemetry_payload(), ensure_ascii=False)
        )
        if controller.latest_slip:
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "handoff_slip",
                        "data": controller.latest_slip,
                    },
                    ensure_ascii=False,
                )
            )
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await manager.disconnect(websocket)
    except Exception:  # noqa: BLE001
        await manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn

    # Bind to 127.0.0.1 by default for branch kiosk safety; set HOST=0.0.0.0 in .env only if LAN access is required.
    uvicorn.run(
        "server:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )
