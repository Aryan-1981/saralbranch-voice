"""FastAPI server bridging the ShaktiSaathi Desk Gemini Live session to a Web UI."""

from __future__ import annotations

import asyncio
from collections import deque
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
import numpy as np
from pydantic import BaseModel
import sounddevice as sd
from websockets.exceptions import ConnectionClosed

from branch_tools import (
    HANDOFF_SLIP_PATH,
    explain_banking_term,
    generate_handoff_slip,
)
from safety_guard import get_counters, sanitize_transcript
from voice_kiosk import (
    CHANNELS,
    INPUT_CHUNK_FRAMES,
    INPUT_SAMPLE_RATE,
    OUTPUT_CHUNK_FRAMES,
    OUTPUT_SAMPLE_RATE,
    PREBUFFER_BYTES,
    SYSTEM_INSTRUCTION,
)

MODEL = "gemini-2.5-flash-native-audio-latest"

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="ShaktiSaathi Desk — SaralBranch Voice")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


NOISE_QUIET_THRESHOLD = 450.0
NOISE_MODERATE_THRESHOLD = 1400.0
RMS_WINDOW_SIZE = max(1, round(INPUT_SAMPLE_RATE / INPUT_CHUNK_FRAMES))
ALLOWED_LANGUAGES = ("Hindi", "Hinglish", "Marathi", "Tamil")


def classify_noise_level(rms: float) -> str:
    """Classify ambient acoustic RMS energy into branch noise bands."""
    if rms < NOISE_QUIET_THRESHOLD:
        return "Quiet"
    if rms < NOISE_MODERATE_THRESHOLD:
        return "Moderate"
    return "Noisy Branch"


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
        self.latest_slip: dict[str, Any] | None = self._load_existing_slip()
        self.pii_blocked_count: int = 0
        self.rms: float = 0.0
        self.noise_level: str = "Quiet"
        self.latency_ms: int | None = None
        self._active_session: genai.live.AsyncSession | None = None
        self._send_lock: asyncio.Lock | None = None

    def telemetry_payload(self) -> dict[str, Any]:
        counters = get_counters()
        return {
            "type": "telemetry",
            "latency_ms": self.latency_ms,
            "noise_level": self.noise_level,
            "rms": round(self.rms, 1),
            "pii_masked": counters["pii_masked"],
            "scam_alerts": counters["scam_alerts"],
            "language": self.language,
        }

    async def broadcast_telemetry(self) -> None:
        await manager.broadcast(self.telemetry_payload())

    async def set_language(self, language: str) -> dict[str, Any]:
        normalized = language.strip().title()
        if normalized not in ALLOWED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported language '{language}'. Choose from: {', '.join(ALLOWED_LANGUAGES)}.",
            )
        self.language = normalized

        session = self._active_session
        send_lock = self._send_lock
        live_updated = False
        if session is not None and send_lock is not None:
            note = (
                f"[SYSTEM NOTE: Switch your spoken language immediately to {normalized} "
                "for all upcoming replies.]"
            )
            try:
                async with send_lock:
                    await session.send_client_content(
                        turns=types.Content(
                            role="user",
                            parts=[types.Part.from_text(text=note)],
                        ),
                        turn_complete=False,
                    )
                live_updated = True
            except Exception:  # noqa: BLE001
                live_updated = False

        await self.broadcast_telemetry()
        if self.status == "active":
            await self._set_status(
                "active",
                f"Listening in {self.language} — OTP Shield Active",
            )
        return {
            "ok": True,
            "language": self.language,
            "live_updated": live_updated,
        }

    @staticmethod
    def _load_existing_slip() -> dict[str, Any] | None:
        if not HANDOFF_SLIP_PATH.exists():
            return None
        try:
            return json.loads(HANDOFF_SLIP_PATH.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None

    async def _set_status(self, status: str, message: str) -> None:
        self.status = status
        self.status_message = message
        await manager.broadcast(
            {
                "type": "status",
                "status": status,
                "message": message,
                "language": self.language,
                "pii_blocked_count": self.pii_blocked_count,
            }
        )

    async def start(self, language: str | None = None) -> dict[str, Any]:
        async with self._lock:
            if language:
                self.language = language.strip()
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

    def _build_config(self) -> types.LiveConnectConfig:
        instruction = SYSTEM_INSTRUCTION
        if self.language:
            instruction = (
                f"{SYSTEM_INSTRUCTION}\n"
                f"PREFERRED LANGUAGE: Reply primarily in {self.language} unless the visitor "
                "switches to another language."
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
            tools=[explain_banking_term, generate_handoff_slip],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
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
        config = self._build_config()

        try:
            while not self._stop_event.is_set():
                try:
                    await self._set_status(
                        "connecting",
                        f"Connecting to {MODEL} (Aoede voice)...",
                    )
                    await self._run_single_session(client, config)
                except ConnectionClosed:
                    if self._stop_event.is_set():
                        break
                    await self._set_status(
                        "connecting",
                        "Connection lost. Reconnecting kiosk session...",
                    )
                    await asyncio.sleep(1)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._set_status("error", f"Voice session error: {exc}")

    async def _run_single_session(
        self,
        client: genai.Client,
        config: types.LiveConnectConfig,
    ) -> None:
        audio_buffer = bytearray()
        buffer_lock = threading.Lock()
        is_buffering = True
        ai_speaking = False
        rms_window: deque[float] = deque(maxlen=RMS_WINDOW_SIZE)
        rms_lock = threading.Lock()
        pending_noise_level: str | None = None
        last_user_audio_ts: float | None = None
        awaiting_first_audio = False
        pause_mic_for_tool = False

        mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=50)
        loop = asyncio.get_running_loop()

        def out_callback(outdata, frames, time_info, status):
            nonlocal is_buffering, ai_speaking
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
                    ai_speaking = True
                elif len(audio_buffer) > 0:
                    chunk = bytes(audio_buffer) + b"\x00" * (
                        needed_bytes - len(audio_buffer)
                    )
                    audio_buffer.clear()
                    is_buffering = True
                    ai_speaking = False
                else:
                    chunk = b"\x00" * needed_bytes
                    is_buffering = True
                    ai_speaking = False

            outdata[:] = np.frombuffer(chunk, dtype=np.int16).reshape(-1, 1)

        def in_callback(indata, frames, time_info, status):
            nonlocal pending_noise_level
            # Compute rolling ~1s RMS energy of incoming 16 kHz audio frames
            frame_rms = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2)))
            with rms_lock:
                rms_window.append(frame_rms)
                avg_rms = sum(rms_window) / len(rms_window)
            self.rms = avg_rms
            level = classify_noise_level(avg_rms)
            if level != self.noise_level:
                self.noise_level = level
                pending_noise_level = level

            # Echo guard: avoid speaker-to-mic feedback while AI audio plays
            # or while the model is processing a tool call response
            if ai_speaking or pause_mic_for_tool:
                return
            if not mic_queue.full():
                loop.call_soon_threadsafe(mic_queue.put_nowait, indata.tobytes())

        async with client.aio.live.connect(model=MODEL, config=config) as session:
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

            async def flush_transcript(
                speaker: str,
                raw_text: str,
                turn_complete: bool,
                already_alerted: bool,
            ) -> bool:
                if not raw_text.strip():
                    return already_alerted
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

            async def telemetry_loop() -> None:
                nonlocal pending_noise_level
                while not self._stop_event.is_set():
                    if pending_noise_level is not None:
                        new_level = pending_noise_level
                        pending_noise_level = None
                        await self.broadcast_telemetry()
                        if new_level == "Noisy Branch" and not ai_speaking:
                            note = (
                                "[SYSTEM NOTE: Background noise is high. Speak slightly "
                                "louder, clearer, and keep replies to 1 short sentence.]"
                            )
                            try:
                                async with send_lock:
                                    await session.send_client_content(
                                        turns=types.Content(
                                            role="user",
                                            parts=[types.Part.from_text(text=note)],
                                        ),
                                        turn_complete=False,
                                    )
                            except Exception:  # noqa: BLE001
                                pass
                    else:
                        await self.broadcast_telemetry()
                    await asyncio.sleep(1.0)

            async def send_mic() -> None:
                nonlocal last_user_audio_ts, awaiting_first_audio
                while not self._stop_event.is_set():
                    pcm_bytes = await mic_queue.get()
                    if pause_mic_for_tool or ai_speaking:
                        continue
                    last_user_audio_ts = time.monotonic()
                    awaiting_first_audio = True
                    async with send_lock:
                        if pause_mic_for_tool:
                            continue
                        await session.send_realtime_input(
                            audio=types.Blob(
                                data=pcm_bytes,
                                mime_type="audio/pcm;rate=16000",
                            )
                        )
                    await asyncio.sleep(0)

            async def receive_audio() -> None:
                nonlocal is_buffering, ai_speaking, awaiting_first_audio
                nonlocal pause_mic_for_tool
                nonlocal visitor_turn_buffer, assistant_turn_buffer
                nonlocal visitor_turn_alerted, assistant_turn_alerted

                while not self._stop_event.is_set():
                    async for response in session.receive():
                        server_content = response.server_content
                        if server_content:
                            if server_content.interrupted:
                                with buffer_lock:
                                    audio_buffer.clear()
                                    is_buffering = True
                                    ai_speaking = False
                                pause_mic_for_tool = False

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

                            if (
                                server_content.output_transcription
                                and server_content.output_transcription.text
                            ):
                                assistant_turn_buffer += (
                                    server_content.output_transcription.text
                                )
                                assistant_turn_alerted = await flush_transcript(
                                    speaker="assistant",
                                    raw_text=assistant_turn_buffer,
                                    turn_complete=False,
                                    already_alerted=assistant_turn_alerted,
                                )

                            if server_content.turn_complete:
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
                                visitor_turn_buffer = ""
                                assistant_turn_buffer = ""
                                visitor_turn_alerted = False
                                assistant_turn_alerted = False
                                awaiting_first_audio = True
                                if pause_mic_for_tool:
                                    while not mic_queue.empty():
                                        try:
                                            mic_queue.get_nowait()
                                        except asyncio.QueueEmpty:
                                            break
                                    pause_mic_for_tool = False

                            if server_content.model_turn:
                                for part in server_content.model_turn.parts:
                                    if part.inline_data and part.inline_data.data:
                                        if awaiting_first_audio and last_user_audio_ts is not None:
                                            self.latency_ms = max(
                                                0,
                                                int(round((time.monotonic() - last_user_audio_ts) * 1000)),
                                            )
                                            awaiting_first_audio = False
                                            await self.broadcast_telemetry()
                                        with buffer_lock:
                                            audio_buffer.extend(part.inline_data.data)

                        if response.tool_call:
                            # Gemini 2.5 native-audio throws WebSocket 1007 CONTENT_TYPE_AUDIO
                            # if realtime mic audio is sent between send_tool_response and the
                            # model's post-tool turn_complete. Pause mic streaming until done.
                            pause_mic_for_tool = True
                            while not mic_queue.empty():
                                try:
                                    mic_queue.get_nowait()
                                except asyncio.QueueEmpty:
                                    break

                            function_responses: list[types.FunctionResponse] = []
                            for fc in response.tool_call.function_calls:
                                args = dict(fc.args or {})
                                if fc.name == "explain_banking_term":
                                    result = explain_banking_term(**args)
                                elif fc.name == "generate_handoff_slip":
                                    result = generate_handoff_slip(**args)
                                    try:
                                        slip_dict = json.loads(result)
                                        self.latest_slip = slip_dict
                                        await manager.broadcast(
                                            {
                                                "type": "handoff_slip",
                                                "data": slip_dict,
                                            }
                                        )
                                    except json.JSONDecodeError:
                                        pass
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
                        latency="high",
                        callback=out_callback,
                    ),
                ):
                    await asyncio.gather(send_mic(), receive_audio(), telemetry_loop())
            finally:
                self._active_session = None
                self._send_lock = None


controller = KioskSessionController()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/start")
async def api_start(payload: StartRequest | None = None) -> dict[str, Any]:
    language = payload.language if payload else None
    return await controller.start(language=language)


@app.post("/api/stop")
async def api_stop() -> dict[str, Any]:
    return await controller.stop()


@app.post("/api/language")
async def api_language(payload: LanguageRequest) -> dict[str, Any]:
    return await controller.set_language(payload.language)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await manager.connect(websocket)
    try:
        await websocket.send_text(
            json.dumps(
                {
                    "type": "status",
                    "status": controller.status,
                    "message": controller.status_message,
                    "language": controller.language,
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
