"""Tests for server.py API validation, origin checks, admin token, and readiness."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
from websockets.frames import Close

import branch_tools
import server


class FakeLiveSession:
    def __init__(
        self,
        controller: server.KioskSessionController,
        messages: list[object],
        message_hook=None,
        tool_response_hook=None,
        receive_batches: list[list[object]] | None = None,
    ):
        self.controller = controller
        self.messages = messages
        self.message_hook = message_hook
        self.tool_response_hook = tool_response_hook
        self.receive_batches = receive_batches
        self.receive_calls = 0
        self.tool_responses: list[object] = []
        self.realtime_inputs: list[object] = []
        self.client_content_calls: list[object] = []
        self.realtime_input_event = asyncio.Event()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def receive(self):
        async def scripted_messages():
            self.receive_calls += 1
            if self.receive_batches is None:
                messages = self.messages
            elif self.receive_batches:
                messages = self.receive_batches.pop(0)
            else:
                self.controller._stop_event.set()
                return

            for message in messages:
                if isinstance(message, BaseException):
                    raise message
                yield message
                if self.message_hook:
                    await self.message_hook(message)
            if self.receive_batches is None or not self.receive_batches:
                self.controller._stop_event.set()

        return scripted_messages()

    async def send_tool_response(self, **kwargs) -> None:
        self.tool_responses.append(kwargs)
        if self.tool_response_hook:
            await self.tool_response_hook(kwargs)

    async def send_client_content(self, **kwargs) -> None:
        self.client_content_calls.append(kwargs)

    async def send_realtime_input(self, **kwargs) -> None:
        self.realtime_inputs.append(kwargs)
        self.realtime_input_event.set()


class FakeAudioStream:
    input_callbacks: list[object] = []
    output_callbacks: list[object] = []

    def __init__(self, callback=None, **kwargs):
        self.callback = callback
        if callback is not None:
            if kwargs.get("samplerate") == server.INPUT_SAMPLE_RATE:
                self.input_callbacks.append(callback)
            else:
                self.output_callbacks.append(callback)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _live_message(
    *,
    input_text: str | None = None,
    input_finished: bool = True,
    output_text: str | None = None,
    interrupted: bool = False,
    turn_complete: bool = False,
    tool_call: object | None = None,
    go_away: object | None = None,
    session_resumption_update: object | None = None,
    model_turn: object | None = None,
    voice_activity_type: object | None = None,
    vad_signal_type: object | None = None,
):
    return SimpleNamespace(
        server_content=SimpleNamespace(
            interrupted=interrupted,
            input_transcription=(
                SimpleNamespace(text=input_text, finished=input_finished)
                if input_text
                else None
            ),
            output_transcription=SimpleNamespace(text=output_text) if output_text else None,
            turn_complete=turn_complete,
            model_turn=model_turn,
        ),
        tool_call=tool_call,
        go_away=go_away,
        session_resumption_update=session_resumption_update,
        voice_activity=(
            SimpleNamespace(voice_activity_type=voice_activity_type)
            if voice_activity_type is not None
            else None
        ),
        voice_activity_detection_signal=(
            SimpleNamespace(vad_signal_type=vad_signal_type)
            if vad_signal_type is not None
            else None
        ),
    )


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "test_slips.db")
    monkeypatch.delenv("KIOSK_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    with TestClient(server.app) as tc:
        yield tc


@pytest.mark.parametrize("bad_lang", ["Marathi", "Tamil", "Telugu", "French"])
def test_language_validation_rejects_unsupported(client: TestClient, bad_lang: str) -> None:
    r1 = client.post("/api/language", json={"language": bad_lang})
    assert r1.status_code == 400

    r2 = client.post("/api/start", json={"language": bad_lang})
    assert r2.status_code == 400


@pytest.mark.parametrize("good_lang", ["Hindi", "Hinglish", "English"])
def test_language_validation_accepts_supported(client: TestClient, good_lang: str) -> None:
    r = client.post("/api/language", json={"language": good_lang})
    assert r.status_code == 200
    assert r.json()["language"] == good_lang


def test_language_change_defers_live_update_without_client_content() -> None:
    controller = server.KioskSessionController()
    controller.status = "active"

    result = asyncio.run(controller.set_language("Hindi"))

    assert result["update_pending"] is True
    assert "Hindi" in controller._pending_system_notes["language"]


def test_live_config_declares_both_tools_blocking() -> None:
    config = server.controller._build_config()
    declarations = config.tools[0].function_declarations

    assert {declaration.name for declaration in declarations} == {
        "explain_banking_term",
        "generate_handoff_slip",
    }
    assert all(
        declaration.behavior == server.types.Behavior.BLOCKING
        for declaration in declarations
    )


def test_language_context_update_waits_until_model_turn_is_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "fake_live_language_note.db")
    FakeAudioStream.input_callbacks.clear()
    FakeAudioStream.output_callbacks.clear()
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()

    async def verify_idle_update(message) -> None:
        if message.server_content.output_transcription:
            await controller.set_language("Hindi")
            await asyncio.sleep(1.05)
            assert session.client_content_calls == []
        if message.server_content.turn_complete:
            assert len(session.client_content_calls) == 1

    session = FakeLiveSession(
        controller,
        [
            _live_message(output_text="One moment."),
            _live_message(turn_complete=True),
        ],
        message_hook=verify_idle_update,
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    update = session.client_content_calls[0]
    assert update["turn_complete"] is False
    assert update["turns"].role == "user"
    assert "Hindi" in update["turns"].parts[0].text


def test_config_prioritizes_selected_english_for_the_first_greeting() -> None:
    controller = server.KioskSessionController()
    controller.language = "English"

    config = controller._build_config()
    instruction = config.system_instruction.parts[0].text

    assert "Greet and reply in English" in instruction
    assert "Do not default to Hindi when English is selected." in instruction
    assert "Greet the visitor exactly once" in instruction
    assert "stop speaking and wait silently" in instruction
    assert "Never repeat or rephrase a question" in instruction
    assert config.proactivity.proactive_audio is True


def test_telemetry_reports_the_active_live_model() -> None:
    assert server.controller.telemetry_payload()["model_name"] == server.MODEL


def test_mic_gate_telemetry_and_visible_debug_state(
    client: TestClient,
) -> None:
    page = client.get("/").text
    gate = server.controller.telemetry_payload()["mic_gate"]

    assert gate["decision"] == "MIC OPEN"
    assert gate["state"] == "Listening for you"
    assert 'id="micGateState"' in page
    assert 'id="debugMicGateDecision"' in page
    assert 'id="debugMicGateReasons"' in page


def test_active_session_logs_mic_gate_inputs_and_transitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "mic_gate_diagnostics.db")
    FakeAudioStream.input_callbacks.clear()
    FakeAudioStream.output_callbacks.clear()
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()

    async def hold_session(message) -> None:
        await asyncio.sleep(1.05)

    session = FakeLiveSession(
        controller,
        [_live_message(output_text="How may I assist you?")],
        message_hook=hold_session,
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    caplog.set_level(logging.INFO, logger="saralbranch")
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    assert "MIC_GATE timestamp=" in caplog.text
    assert "playback_buffer_bytes=" in caplog.text
    assert "model_busy=True" in caplog.text
    assert "ring_buffer_size=" in caplog.text
    assert "MIC_GATE change timestamp=" in caplog.text


def test_receive_loop_reenters_after_turn_and_skips_messages_without_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "receive_reentry.db")
    FakeAudioStream.input_callbacks.clear()
    FakeAudioStream.output_callbacks.clear()
    controller = server.KioskSessionController()
    controller.session_id = "receive-reentry"
    controller._stop_event = asyncio.Event()
    visitor_text = "My name is Aryan Bhargava and I want a name change."
    session = FakeLiveSession(
        controller,
        [],
        receive_batches=[
            [SimpleNamespace(tool_call=None)],
            [_live_message(output_text="How may I assist you?", turn_complete=True)],
            [_live_message(input_text=visitor_text, turn_complete=True)],
        ],
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    events: list[dict[str, object]] = []

    async def capture_event(event: dict[str, object]) -> None:
        events.append(event)

    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
        patch.object(server.manager, "broadcast", capture_event),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    assert session.receive_calls == 3
    assert controller.visitor_name == "Aryan Bhargava"
    assert controller.requested_service == "dob-name-change"
    assert any(
        event.get("type") == "transcript"
        and event.get("speaker") == "visitor"
        and event.get("text") == visitor_text
        for event in events
    )


def test_audio_placement_tip_appears_below_the_start_button(client: TestClient) -> None:
    page = client.get("/").text
    button_position = page.index('id="sessionBtn"')
    tip_position = page.index("Use headphones or a speaker far from the microphone.")

    assert button_position < tip_position


@pytest.mark.parametrize(
    ("configured_model", "expected_model"),
    [(None, "gemini-3.8-live"), ("test-live-model", "test-live-model")],
)
def test_model_uses_environment_override_or_gemini_38_default(
    tmp_path: Path,
    configured_model: str | None,
    expected_model: str,
) -> None:
    env = {
        "PYTHONPATH": str(Path(server.__file__).resolve().parent),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if configured_model is not None:
        env["GEMINI_MODEL"] = configured_model
    script = (
        "import dotenv\n"
        "dotenv.load_dotenv = lambda *args, **kwargs: None\n"
        "import server, voice_kiosk\n"
        "print(voice_kiosk.MODEL)\n"
        "print(server.MODEL)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.splitlines() == [expected_model, expected_model]


def test_reconnect_config_resumes_and_preserves_a_non_greeting_summary() -> None:
    controller = server.KioskSessionController()
    initial_config = controller._build_config()
    assert initial_config.session_resumption is not None
    assert initial_config.session_resumption.handle is None

    controller._has_connected_session = True
    controller._session_resumption_handle = "resume-handle"
    controller.visitor_name = "Aryan"
    controller.requested_service = "dob-name-change"
    resumed_config = controller._build_config()
    instruction = resumed_config.system_instruction.parts[0].text

    assert resumed_config.session_resumption.handle == "resume-handle"
    assert "Visitor name: Aryan" in instruction
    assert "Requested service: dob-name-change" in instruction
    assert "Do not greet the visitor again" in instruction


def test_audio_config_uses_patient_turn_taking_settings() -> None:
    import voice_kiosk

    config = server.controller._build_config()
    activity_detection = (
        config.realtime_input_config.automatic_activity_detection
    )

    assert activity_detection.silence_duration_ms == voice_kiosk.END_OF_SPEECH_SILENCE_MS
    assert activity_detection.silence_duration_ms == 700
    assert activity_detection.prefix_padding_ms == voice_kiosk.PREFIX_PADDING_MS
    assert activity_detection.prefix_padding_ms >= 250
    assert activity_detection.start_of_speech_sensitivity == (
        server.types.StartSensitivity[
            f"START_SENSITIVITY_{voice_kiosk.START_OF_SPEECH_SENSITIVITY}"
        ]
    )
    assert activity_detection.end_of_speech_sensitivity == (
        server.types.EndSensitivity[
            f"END_SENSITIVITY_{voice_kiosk.END_OF_SPEECH_SENSITIVITY}"
        ]
    )
    assert config.realtime_input_config.activity_handling == (
        server.types.ActivityHandling.NO_INTERRUPTION
    )
    assert voice_kiosk.OUTPUT_CHUNK_FRAMES == 2048
    assert voice_kiosk.OUTPUT_LATENCY == "low"
    assert voice_kiosk.PREBUFFER_MS == 150


def test_startup_logs_effective_live_activity_detection(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(server, "check_kiosk_readiness", lambda: (True, "ready"))
    caplog.set_level(logging.INFO, logger="saralbranch")

    async def start_and_stop_lifespan() -> None:
        async with server.lifespan(server.app):
            pass

    asyncio.run(start_and_stop_lifespan())
    detection = server.build_realtime_input_config().automatic_activity_detection

    assert "Gemini Live activity detection configured" in caplog.text
    assert f"end_of_speech_sensitivity={detection.end_of_speech_sensitivity}" in caplog.text
    assert f"silence_duration_ms={detection.silence_duration_ms}" in caplog.text
    assert detection.silence_duration_ms == 700


def test_audio_captured_while_model_turn_is_busy_is_sent_without_playback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "fake_live_busy.db")
    FakeAudioStream.input_callbacks.clear()
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()
    mic_audio = server.np.full(
        (server.INPUT_CHUNK_FRAMES, 1),
        3000,
        dtype=server.np.int16,
    )

    async def inject_speech(message) -> None:
        content = message.server_content
        if content.input_transcription:
            FakeAudioStream.input_callbacks[0](
                mic_audio,
                server.INPUT_CHUNK_FRAMES,
                None,
                None,
            )
            await asyncio.wait_for(session.realtime_input_event.wait(), timeout=1)
            assert len(session.realtime_inputs) == 1
        if content.turn_complete:
            await asyncio.sleep(0.05)

    session = FakeLiveSession(
        controller,
        [
            _live_message(
                input_text="Hello",
                voice_activity_type=server.types.VoiceActivityType.ACTIVITY_END,
            ),
            _live_message(output_text="One moment, please."),
            _live_message(turn_complete=True),
        ],
        message_hook=inject_speech,
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    assert len(session.realtime_inputs) == 1


def test_mic_audio_is_discarded_until_playback_tail_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import voice_kiosk

    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "fake_live_echo_tail.db")
    FakeAudioStream.input_callbacks.clear()
    FakeAudioStream.output_callbacks.clear()
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()
    mic_audio = server.np.full(
        (server.INPUT_CHUNK_FRAMES, 1),
        3000,
        dtype=server.np.int16,
    )
    audio_data = server.np.full(4096, 100, dtype=server.np.int16).tobytes()
    model_turn = SimpleNamespace(
        parts=[SimpleNamespace(inline_data=SimpleNamespace(data=audio_data))]
    )

    def inject_mic_audio() -> None:
        FakeAudioStream.input_callbacks[0](
            mic_audio,
            server.INPUT_CHUNK_FRAMES,
            None,
            None,
        )

    async def verify_audio_gate(message) -> None:
        content = message.server_content
        if content.model_turn:
            inject_mic_audio()
            assert session.realtime_inputs == []
        elif not content.turn_complete:
            inject_mic_audio()
            assert session.realtime_inputs == []
        if content.turn_complete:
            output = server.np.zeros(
                (server.OUTPUT_CHUNK_FRAMES, 1),
                dtype=server.np.int16,
            )
            callback = FakeAudioStream.output_callbacks[0]
            callback(output, server.OUTPUT_CHUNK_FRAMES, None, None)
            assert output.any()
            inject_mic_audio()
            assert session.realtime_inputs == []

            callback(output, server.OUTPUT_CHUNK_FRAMES, None, None)
            assert output.any()
            inject_mic_audio()
            assert session.realtime_inputs == []

            callback(output, server.OUTPUT_CHUNK_FRAMES, None, None)
            inject_mic_audio()
            assert session.realtime_inputs == []
            await asyncio.sleep(0.2)
            inject_mic_audio()
            assert session.realtime_inputs == []

            await asyncio.sleep(0.45)
            inject_mic_audio()
            await asyncio.wait_for(session.realtime_input_event.wait(), timeout=1)

    session = FakeLiveSession(
        controller,
        [
            _live_message(model_turn=model_turn),
            _live_message(),
            _live_message(turn_complete=True),
        ],
        message_hook=verify_audio_gate,
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    assert voice_kiosk.ECHO_GUARD_TAIL_MS == 400
    assert len(session.realtime_inputs) == 1
    assert session.realtime_inputs[0]["audio"].data == mic_audio.tobytes()


def test_mic_gate_watchdog_reopens_stuck_empty_playback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "mic_gate_watchdog.db")
    monkeypatch.setattr(server, "MIC_GATE_WATCHDOG_SECONDS", 0.05)
    FakeAudioStream.input_callbacks.clear()
    FakeAudioStream.output_callbacks.clear()
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()
    mic_audio = server.np.full(
        (server.INPUT_CHUNK_FRAMES, 1),
        3000,
        dtype=server.np.int16,
    )
    model_turn = SimpleNamespace(
        parts=[
            SimpleNamespace(
                inline_data=SimpleNamespace(
                    data=server.np.full(4096, 100, dtype=server.np.int16).tobytes()
                )
            )
        ]
    )

    def inject_mic_audio() -> None:
        FakeAudioStream.input_callbacks[0](
            mic_audio,
            server.INPUT_CHUNK_FRAMES,
            None,
            None,
        )

    async def hold_output_device_busy(message) -> None:
        if not message.server_content.model_turn:
            return
        inject_mic_audio()
        assert session.realtime_inputs == []
        output = server.np.zeros(
            (server.OUTPUT_CHUNK_FRAMES, 1),
            dtype=server.np.int16,
        )
        callback = FakeAudioStream.output_callbacks[0]
        callback(output, server.OUTPUT_CHUNK_FRAMES, None, None)
        callback(output, server.OUTPUT_CHUNK_FRAMES, None, None)
        await asyncio.sleep(0.08)
        inject_mic_audio()
        await asyncio.wait_for(session.realtime_input_event.wait(), timeout=1)
        await asyncio.sleep(0.01)

    session = FakeLiveSession(
        controller,
        [_live_message(model_turn=model_turn)],
        message_hook=hold_output_device_busy,
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    caplog.set_level(logging.INFO, logger="saralbranch")
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    assert len(session.realtime_inputs) == 1
    assert any(
        event["event"] == "mic_gate_watchdog_reopened"
        for event in controller.last_events()
    )
    assert "MIC_GATE watchdog reopened mic" in caplog.text


def test_missing_turn_complete_does_not_leave_thinking_state_stuck(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "thinking_state_timeout.db")
    monkeypatch.setattr(server, "MODEL_BUSY_IDLE_SECONDS", 0.05)
    FakeAudioStream.input_callbacks.clear()
    FakeAudioStream.output_callbacks.clear()
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()

    async def keep_session_active(_message) -> None:
        await asyncio.sleep(1.1)

    session = FakeLiveSession(
        controller,
        [_live_message(output_text="How may I assist you?")],
        message_hook=keep_session_active,
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    gate = controller.telemetry_payload()["mic_gate"]
    assert gate["decision"] == "MIC OPEN"
    assert gate["state"] == "Listening for you"
    assert gate["model_busy"] is False


def test_real_visitor_after_playback_tail_keeps_name_and_creates_slip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import voice_kiosk

    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "fake_live_post_tail_slip.db")
    FakeAudioStream.input_callbacks.clear()
    FakeAudioStream.output_callbacks.clear()
    controller = server.KioskSessionController()
    controller.session_id = "fake-live-post-tail-slip"
    controller.language = "English"
    controller._stop_event = asyncio.Event()
    assistant_text = "Please let me know how I can help you today."
    visitor_text = "My name is Aryan Bhargava and I want a name change."
    mic_audio = server.np.full(
        (server.INPUT_CHUNK_FRAMES, 1),
        3000,
        dtype=server.np.int16,
    )
    audio_data = server.np.full(4096, 100, dtype=server.np.int16).tobytes()
    model_turn = SimpleNamespace(
        parts=[SimpleNamespace(inline_data=SimpleNamespace(data=audio_data))]
    )
    playback_finished = False

    async def finish_initial_playback(message) -> None:
        nonlocal playback_finished
        if message.server_content.model_turn and not playback_finished:
            output = server.np.zeros(
                (server.OUTPUT_CHUNK_FRAMES, 1),
                dtype=server.np.int16,
            )
            callback = FakeAudioStream.output_callbacks[0]
            callback(output, server.OUTPUT_CHUNK_FRAMES, None, None)
            callback(output, server.OUTPUT_CHUNK_FRAMES, None, None)
            callback(output, server.OUTPUT_CHUNK_FRAMES, None, None)
            playback_finished = True
            await asyncio.sleep(
                voice_kiosk.ECHO_GUARD_TAIL_MS / 1000 + 0.05
            )
            FakeAudioStream.input_callbacks[0](
                mic_audio,
                server.INPUT_CHUNK_FRAMES,
                None,
                None,
            )
            await asyncio.wait_for(session.realtime_input_event.wait(), timeout=1)

    session = FakeLiveSession(
        controller,
        [
            _live_message(output_text=assistant_text, model_turn=model_turn),
            _live_message(input_text=visitor_text, turn_complete=True),
            _live_message(output_text="I will prepare your slip now."),
            _live_message(turn_complete=True),
        ],
        message_hook=finish_initial_playback,
    )
    events: list[dict[str, object]] = []

    async def capture_event(event: dict[str, object]) -> None:
        events.append(event)

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
        patch.object(server.manager, "broadcast", capture_event),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    visitor_transcripts = [
        event
        for event in events
        if event.get("type") == "transcript"
        and event.get("speaker") == "visitor"
    ]
    slips = [event for event in events if event.get("type") == "handoff_slip"]
    assert visitor_transcripts
    assert controller.visitor_name == "Aryan Bhargava"
    assert controller.requested_service == "dob-name-change"
    assert len(session.realtime_inputs) == 1
    assert session.realtime_inputs[0]["audio"].data == mic_audio.tobytes()
    assert len(slips) == 1
    assert slips[0]["data"]["visitor_name"] == "Aryan Bhargava"
    assert any("Birth Certificate" in doc for doc in slips[0]["data"]["required_documents"])


def test_finished_transcript_segment_does_not_close_mic_without_vad_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        branch_tools,
        "DB_PATH",
        tmp_path / "fake_live_transcript_segment.db",
    )
    FakeAudioStream.input_callbacks.clear()
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()
    mic_audio = server.np.full(
        (server.INPUT_CHUNK_FRAMES, 1),
        3000,
        dtype=server.np.int16,
    )

    async def inject_speech(message) -> None:
        if message.server_content.input_transcription:
            FakeAudioStream.input_callbacks[0](
                mic_audio,
                server.INPUT_CHUNK_FRAMES,
                None,
                None,
            )
            await asyncio.wait_for(session.realtime_input_event.wait(), timeout=1)

    session = FakeLiveSession(
        controller,
        [_live_message(input_text="My name is", input_finished=True)],
        message_hook=inject_speech,
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    assert len(session.realtime_inputs) == 1
    assert session.realtime_inputs[0]["audio"].data == mic_audio.tobytes()


def test_fake_live_multi_part_audio_and_transcript_reach_the_ui_and_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "fake_live_audio.db")
    FakeAudioStream.input_callbacks.clear()
    FakeAudioStream.output_callbacks.clear()
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()
    audio_chunks = [
        server.np.full(2048, sample, dtype=server.np.int16).tobytes()
        for sample in (100, 200)
    ]
    model_turn = SimpleNamespace(
        parts=[
            SimpleNamespace(
                inline_data=SimpleNamespace(data=audio_chunk),
            )
            for audio_chunk in audio_chunks
        ]
    )
    events: list[dict[str, object]] = []

    async def play_audio_chunk(message) -> None:
        if message.server_content.model_turn:
            for _ in audio_chunks:
                output = server.np.zeros(
                    (server.OUTPUT_CHUNK_FRAMES, 1),
                    dtype=server.np.int16,
                )
                FakeAudioStream.output_callbacks[0](
                    output,
                    server.OUTPUT_CHUNK_FRAMES,
                    None,
                    None,
                )
                assert output.any()

    async def capture_event(event: dict[str, object]) -> None:
        events.append(event)

    session = FakeLiveSession(
        controller,
        [
            _live_message(
                output_text="I heard your request.",
                model_turn=model_turn,
                turn_complete=True,
            )
        ],
        message_hook=play_audio_chunk,
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
        patch.object(server.manager, "broadcast", capture_event),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))
    assert any(
        event.get("type") == "transcript"
        and event.get("speaker") == "assistant"
        and event.get("text") == "I heard your request."
        for event in events
    )


def test_recent_assistant_echo_is_dropped_before_visitor_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "fake_live_echo_text.db")
    FakeAudioStream.input_callbacks.clear()
    FakeAudioStream.output_callbacks.clear()
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()
    echo_text = "My name is Aryan Bhargava and I want a name change."
    original_remember_details = controller.remember_visitor_details
    detected_transcripts: list[tuple[str, bool]] = []
    sanitized_transcripts: list[str] = []
    original_sanitize = server.sanitize_transcript

    def remember_details(transcript: str, *, extract_name: bool = True):
        detected_transcripts.append((transcript, extract_name))
        if extract_name:
            return original_remember_details(
                transcript,
                extract_name=extract_name,
            )
        return None

    def sanitize_transcript(transcript: str, **kwargs):
        sanitized_transcripts.append(transcript)
        return original_sanitize(transcript, **kwargs)

    monkeypatch.setattr(controller, "remember_visitor_details", remember_details)
    monkeypatch.setattr(server, "sanitize_transcript", sanitize_transcript)
    events: list[dict[str, object]] = []

    async def capture_event(event: dict[str, object]) -> None:
        events.append(event)

    session = FakeLiveSession(
        controller,
        [
            _live_message(output_text=echo_text),
            _live_message(input_text=echo_text, turn_complete=True),
        ],
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    caplog.set_level(logging.INFO, logger="saralbranch")
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
        patch.object(server.manager, "broadcast", capture_event),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    assert not any(extract_name for _, extract_name in detected_transcripts)
    assert sanitized_transcripts == [echo_text, echo_text]
    assert controller.visitor_name is None
    assert controller.requested_service is None
    assert not any(
        event.get("type") == "transcript"
        and event.get("speaker") == "visitor"
        for event in events
    )
    assert any(event.get("event") == "echo_transcript_dropped" for event in controller.last_events())
    assert f"Dropped echo transcript: {echo_text}" in caplog.text


def test_fuzzy_echo_overlap_requires_more_than_sixty_percent() -> None:
    assert server._is_echo_overlap("I assist yuo", "I can assist you.")
    assert not server._is_echo_overlap(
        "I can help with account",
        "I can help you.",
    )


def test_playback_rms_echo_guard_drops_low_level_echo_but_keeps_clear_speech(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_kiosk

    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "playback_rms_echo_guard.db")
    FakeAudioStream.input_callbacks.clear()
    FakeAudioStream.output_callbacks.clear()
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()
    audio_data = server.np.full(4096, 2000, dtype=server.np.int16).tobytes()
    model_turn = SimpleNamespace(
        parts=[SimpleNamespace(inline_data=SimpleNamespace(data=audio_data))]
    )
    low_level_echo = server.np.full(
        (server.INPUT_CHUNK_FRAMES, 1),
        100,
        dtype=server.np.int16,
    )
    visitor_speech = server.np.full(
        (server.INPUT_CHUNK_FRAMES, 1),
        5000,
        dtype=server.np.int16,
    )

    async def verify_software_echo_filter(message) -> None:
        if not message.server_content.model_turn:
            return
        output = server.np.zeros(
            (server.OUTPUT_CHUNK_FRAMES, 1),
            dtype=server.np.int16,
        )
        callback = FakeAudioStream.output_callbacks[0]
        callback(output, server.OUTPUT_CHUNK_FRAMES, None, None)
        callback(output, server.OUTPUT_CHUNK_FRAMES, None, None)
        callback(output, server.OUTPUT_CHUNK_FRAMES, None, None)
        await asyncio.sleep(voice_kiosk.ECHO_GUARD_TAIL_MS / 1000 + 0.05)

        FakeAudioStream.input_callbacks[0](
            low_level_echo,
            server.INPUT_CHUNK_FRAMES,
            None,
            None,
        )
        await asyncio.sleep(0)
        assert session.realtime_inputs == []

        FakeAudioStream.input_callbacks[0](
            visitor_speech,
            server.INPUT_CHUNK_FRAMES,
            None,
            None,
        )
        await asyncio.wait_for(session.realtime_input_event.wait(), timeout=1)

    session = FakeLiveSession(
        controller,
        [_live_message(model_turn=model_turn)],
        message_hook=verify_software_echo_filter,
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    assert len(session.realtime_inputs) == 1
    assert session.realtime_inputs[0]["audio"].data == visitor_speech.tobytes()
    assert any(
        event["event"] == "software_echo_guard_drop"
        for event in controller.last_events()
    )


def test_no_mic_audio_is_sent_while_tool_response_is_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "fake_live_tool_gate.db")
    FakeAudioStream.input_callbacks.clear()
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()

    mic_audio = server.np.full(
        (server.INPUT_CHUNK_FRAMES, 1),
        1000,
        dtype=server.np.int16,
    )

    async def inject_before_tool_response(_kwargs) -> None:
        FakeAudioStream.input_callbacks[0](
            mic_audio,
            server.INPUT_CHUNK_FRAMES,
            None,
            None,
        )
        await asyncio.sleep(0.02)
        assert session.realtime_inputs == []

    async def inject_after_tool_response(message) -> None:
        if message.server_content and message.server_content.turn_complete:
            FakeAudioStream.input_callbacks[0](
                mic_audio,
                server.INPUT_CHUNK_FRAMES,
                None,
                None,
            )
            await asyncio.wait_for(session.realtime_input_event.wait(), timeout=1)

    tool_call = SimpleNamespace(
        function_calls=[
            SimpleNamespace(
                id="explain-1",
                name="explain_banking_term",
                args={"term": "kyc"},
            )
        ]
    )
    session = FakeLiveSession(
        controller,
        [
            _live_message(tool_call=tool_call),
            _live_message(turn_complete=True),
        ],
        message_hook=inject_after_tool_response,
        tool_response_hook=inject_before_tool_response,
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    assert len(session.tool_responses) == 1
    assert len(session.realtime_inputs) == 1


def test_model_tool_call_deduplicates_an_earlier_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "fake_live_tool_dedupe.db")
    controller = server.KioskSessionController()
    controller.session_id = "fake-live-tool-dedupe"
    controller.language = "English"
    controller._stop_event = asyncio.Event()
    tool_call = SimpleNamespace(
        function_calls=[
            SimpleNamespace(
                id="slip-1",
                name="generate_handoff_slip",
                args={
                    "visitor_name": "Aryan",
                    "service_type": "dob-name-change",
                    "issue_summary": "Name change",
                },
            )
        ]
    )
    session = FakeLiveSession(
        controller,
        [
            _live_message(
                input_text="Mera naam Aryan hai, mujhe naam change karwana hai"
            ),
            _live_message(output_text="I will create your slip."),
            _live_message(tool_call=tool_call),
            _live_message(turn_complete=True),
        ],
    )
    events: list[dict[str, object]] = []

    async def capture_event(event: dict[str, object]) -> None:
        events.append(event)

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
        patch.object(server.manager, "broadcast", capture_event),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    slips = [event for event in events if event["type"] == "handoff_slip"]
    assert len(slips) == 1
    assert len(session.tool_responses) == 1
    assert session.realtime_inputs == []
    assert session.client_content_calls == []


def test_api_error_reconnects_with_visitor_summary_and_resumption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "fake_live_reconnect.db")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    controller = server.KioskSessionController()
    controller.session_id = "fake-live-reconnect"
    controller.language = "English"
    controller._stop_event = asyncio.Event()
    api_error = server.genai_errors.APIError(
        1007,
        {"message": "CONTENT_TYPE_AUDIO"},
    )
    sessions = [
        FakeLiveSession(
            controller,
            [
                _live_message(
                    input_text="Mera naam Aryan hai, mujhe naam change karwana hai",
                    session_resumption_update=SimpleNamespace(
                        new_handle="resume-after-error",
                        resumable=True,
                    ),
                ),
                _live_message(go_away=SimpleNamespace(time_left="1s")),
                api_error,
            ],
        ),
        FakeLiveSession(controller, [_live_message(turn_complete=True)]),
    ]
    all_sessions = list(sessions)
    configs: list[object] = []

    def connect(*, model, config):
        configs.append(config)
        return sessions.pop(0)

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=connect))
    )
    events: list[dict[str, object]] = []

    async def capture_event(event: dict[str, object]) -> None:
        events.append(event)

    original_sleep = asyncio.sleep

    async def fast_sleep(seconds: float) -> None:
        await original_sleep(0)

    with (
        patch.object(server.genai, "Client", return_value=fake_client),
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
        patch.object(server.manager, "broadcast", capture_event),
        patch.object(server.asyncio, "sleep", fast_sleep),
    ):
        asyncio.run(controller._run_loop())

    assert len(configs) == 2
    assert configs[1].session_resumption.handle == "resume-after-error"
    resumed_instruction = configs[1].system_instruction.parts[0].text
    assert "Visitor name: Aryan" in resumed_instruction
    assert "Requested service: dob-name-change" in resumed_instruction
    assert "Do not greet the visitor again" in resumed_instruction
    assert all(not session.client_content_calls for session in all_sessions)
    slip_events = [event for event in events if event["type"] == "handoff_slip"]
    assert len(slip_events) == 1
    assert controller.latest_slip is not None
    assert controller.latest_slip["visitor_name"] == "Aryan"


@pytest.mark.parametrize(
    "disconnect",
    [
        server.genai_errors.APIError(1000, {"message": "normal websocket closure"}),
        server.genai_errors.APIError(1011, {"message": "internal websocket error"}),
        ConnectionClosedOK(Close(1000, "OK"), None),
        ConnectionClosedError(Close(1011, "Internal error"), None),
    ],
)
def test_websocket_disconnect_reconnects_without_losing_visitor_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    disconnect: BaseException,
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "disconnect_reconnect.db")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    controller = server.KioskSessionController()
    controller.session_id = "disconnect-reconnect"
    controller.language = "English"
    controller._stop_event = asyncio.Event()
    sessions = [
        FakeLiveSession(
            controller,
            [
                _live_message(
                    input_text="Mera naam Aryan hai, mujhe naam change karwana hai",
                    session_resumption_update=SimpleNamespace(
                        new_handle="resume-after-disconnect",
                        resumable=True,
                    ),
                ),
                disconnect,
            ],
        ),
        FakeLiveSession(controller, [_live_message(turn_complete=True)]),
    ]
    configs: list[object] = []

    def connect(*, model, config):
        configs.append(config)
        return sessions.pop(0)

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=connect))
    )
    events: list[dict[str, object]] = []

    async def capture_event(event: dict[str, object]) -> None:
        events.append(event)

    original_sleep = asyncio.sleep

    async def fast_sleep(seconds: float) -> None:
        await original_sleep(0)

    loop = asyncio.new_event_loop()
    loop_errors: list[dict[str, object]] = []
    loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))
    try:
        with (
            patch.object(server.genai, "Client", return_value=fake_client),
            patch.object(server.sd, "InputStream", FakeAudioStream),
            patch.object(server.sd, "OutputStream", FakeAudioStream),
            patch.object(server.manager, "broadcast", capture_event),
            patch.object(server.asyncio, "sleep", fast_sleep),
        ):
            loop.run_until_complete(controller._run_loop())
            loop.run_until_complete(original_sleep(0))
    finally:
        loop.close()

    assert len(configs) == 2
    assert configs[1].session_resumption.handle == "resume-after-disconnect"
    resumed_instruction = configs[1].system_instruction.parts[0].text
    assert "Visitor name: Aryan" in resumed_instruction
    assert "Requested service: dob-name-change" in resumed_instruction
    assert "Preferred language: English" in resumed_instruction
    assert "Do not greet the visitor again" in resumed_instruction
    assert controller.visitor_name == "Aryan"
    assert controller.requested_service == "dob-name-change"
    assert controller.language == "English"
    assert controller._stop_event.is_set()
    assert not loop_errors
    assert "Live session worker receive_audio raised an exception" in caplog.text
    assert "Traceback" in caplog.text
    statuses = [event for event in events if event.get("type") == "status"]
    assert any("Reconnecting" in str(event.get("message")) for event in statuses)
    assert any("Listening" in str(event.get("message")) for event in statuses)


def test_five_failed_reconnects_show_restart_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()
    sessions = [
        FakeLiveSession(
            controller,
            [server.genai_errors.APIError(1011, {"message": "internal error"})],
        )
        for _ in range(server.MAX_RECONNECT_ATTEMPTS)
    ]

    def connect(*, model, config):
        return sessions.pop(0)

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=connect))
    )
    events: list[dict[str, object]] = []

    async def capture_event(event: dict[str, object]) -> None:
        events.append(event)

    original_sleep = asyncio.sleep

    async def fast_sleep(seconds: float) -> None:
        await original_sleep(0)

    with (
        patch.object(server.genai, "Client", return_value=fake_client),
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
        patch.object(server.manager, "broadcast", capture_event),
        patch.object(server.asyncio, "sleep", fast_sleep),
    ):
        asyncio.run(controller._run_loop())

    assert len(sessions) == 0
    assert controller.status == "error"
    assert "after 5 attempts" in controller.status_message
    assert "Tap to start again" in controller.status_message
    assert "Tap to start again" in (server.STATIC_DIR / "index.html").read_text()


def test_origin_rejection_post_and_websocket(client: TestClient) -> None:
    bad = client.post(
        "/api/language",
        json={"language": "Hindi"},
        headers={"Origin": "https://evil.example"},
    )
    assert bad.status_code == 403
    bad_slip = client.post(
        "/api/slip",
        headers={"Origin": "https://evil.example"},
    )
    assert bad_slip.status_code == 403

    good = client.post(
        "/api/language",
        json={"language": "Hindi"},
        headers={"Origin": "http://127.0.0.1:8000", "Host": "127.0.0.1:8000"},
    )
    assert good.status_code == 200

    with pytest.raises(Exception):
        with client.websocket_connect("/ws", headers={"Origin": "https://evil.example"}):
            pass

    with client.websocket_connect(
        "/ws",
        headers={"Origin": "http://localhost:8000", "Host": "localhost:8000"},
    ) as ws:
        msg = ws.receive_json()
        assert msg["type"] == "status"


def test_admin_token_enforced_when_set(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIOSK_ADMIN_TOKEN", "topsecret")
    assert client.post("/api/stop").status_code == 401
    assert client.post("/api/start", json={"language": "Hindi"}).status_code == 401

    ok_stop = client.post("/api/stop", headers={"X-Admin-Token": "topsecret"})
    assert ok_stop.status_code == 200


def test_latest_slip_endpoint_per_session(client: TestClient) -> None:
    slip = json.loads(
        branch_tools.generate_handoff_slip("Kiran", "fd-rd", "Open FD", language="English", session_id="s-kiran")
    )
    resp = client.get("/api/slips/latest", params={"session_id": "s-kiran"})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["slip"]["token"] == slip["token"]
    assert payload["slip"]["visitor_name"] == "Kiran"


def test_transcript_detection_and_create_slip_endpoint(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript = "Mera naam Aryan hai, mujhe naam change karwana hai"
    assert server._extract_visitor_name(transcript) == "Aryan"
    assert server._detect_service(transcript) == "dob-name-change"
    english_transcript = "My name is Aryan Bhargava and I want a name change."
    assert server._extract_visitor_name(english_transcript) == "Aryan Bhargava"
    assert server._detect_service(english_transcript) == "dob-name-change"
    hindi_transcript = (
        "मेरा नाम आर्यन कुमार भार्गव है मुझे आर्यन कुमार भार्गव से "
        "आर्यन कुमार शर्मा करवाना है"
    )
    assert server._extract_visitor_name(hindi_transcript) == "आर्यन कुमार भार्गव"
    assert server._detect_service(hindi_transcript) == "dob-name-change"

    monkeypatch.setattr(server.controller, "visitor_name", "Aryan")
    monkeypatch.setattr(server.controller, "requested_service", "dob-name-change")
    monkeypatch.setattr(server.controller, "issue_summary", "Name change")
    monkeypatch.setattr(server.controller, "language", "English")
    monkeypatch.setattr(server.controller, "_last_slip_signature", None)
    monkeypatch.setattr(server.controller, "_last_slip_at", None)
    response = client.post(
        "/api/slip",
        headers={"Origin": "http://localhost:8000", "Host": "localhost:8000"},
    )

    assert response.status_code == 200
    slip = response.json()["slip"]
    assert slip["visitor_name"] == "Aryan"
    assert slip["service_type"] == "dob-name-change"
    assert any("Birth Certificate" in doc for doc in slip["required_documents"])
    duplicate = client.post("/api/slip")
    assert duplicate.json()["slip"]["token"] == slip["token"]
    page = client.get("/").text
    assert "Create my slip" in page
    assert "recent Live session events" in page


def test_debug_events_are_loopback_only_bounded_and_admin_protected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KIOSK_ADMIN_TOKEN", raising=False)
    with server.controller._events_lock:
        server.controller._events.clear()
    for index in range(55):
        server.controller.record_event("test_event", index=index)

    with TestClient(
        server.app,
        client=("192.0.2.5", 50000),
    ) as remote_client:
        assert remote_client.get("/api/debug/last-events").status_code == 403

    with TestClient(
        server.app,
        client=("127.0.0.1", 50000),
    ) as local_client:
        response = local_client.get("/api/debug/last-events")
        assert response.status_code == 200
        events = response.json()["events"]
        assert len(events) == 50
        assert events[0]["index"] == 5
        assert events[-1]["index"] == 54

        monkeypatch.setenv("KIOSK_ADMIN_TOKEN", "debug-secret")
        assert local_client.get("/api/debug/last-events").status_code == 401
        authorized = local_client.get(
            "/api/debug/last-events",
            headers={"Authorization": "Bearer debug-secret"},
        )
        assert authorized.status_code == 200


def test_cut_off_slip_reply_uses_transcript_fallback_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "fake_live_slips.db")
    controller = server.KioskSessionController()
    controller.session_id = "fake-live-fallback"
    controller.language = "English"
    controller._stop_event = asyncio.Event()
    session = FakeLiveSession(
        controller,
        [
            _live_message(
                input_text=(
                    "मेरा नाम आर्यन कुमार भार्गव है मुझे आर्यन कुमार भार्गव से "
                    "आर्यन कुमार शर्मा करवाना है"
                )
            ),
            _live_message(
                output_text=(
                    "ठीक है, नाम बदलने के लिए एक हैंडऑफ़ स्लिप तैयार करता हूँ"
                )
            ),
            _live_message(interrupted=True),
        ],
    )
    events: list[dict[str, object]] = []

    async def capture_event(event: dict[str, object]) -> None:
        events.append(event)

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
        patch.object(server.manager, "broadcast", capture_event),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    slips = [event for event in events if event["type"] == "handoff_slip"]
    assert len(slips) == 1
    assert controller.latest_slip is not None
    assert controller.latest_slip["visitor_name"] == "आर्यन कुमार भार्गव"
    assert controller.latest_slip["service_type"] == "dob-name-change"


def test_live_resumption_update_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branch_tools, "DB_PATH", tmp_path / "fake_live_resume.db")
    controller = server.KioskSessionController()
    controller._stop_event = asyncio.Event()
    session = FakeLiveSession(
        controller,
        [
            _live_message(
                session_resumption_update=SimpleNamespace(
                    new_handle="resume-handle-v2",
                    resumable=True,
                )
            )
        ],
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(connect=lambda **kwargs: session)
        )
    )
    with (
        patch.object(server.sd, "InputStream", FakeAudioStream),
        patch.object(server.sd, "OutputStream", FakeAudioStream),
    ):
        asyncio.run(controller._run_single_session(fake_client, None))

    assert controller._session_resumption_handle == "resume-handle-v2"


def test_start_returns_friendly_error_when_mic_missing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    with patch("server.sd.query_devices", return_value=[]):
        resp = client.post("/api/start", json={"language": "Hinglish"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is False
        assert data["status"] == "error"
        assert "microphone" in data["message"].lower()
