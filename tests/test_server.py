"""Tests for server.py API validation, origin checks, admin token, and readiness."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import pytest

import branch_tools
import server


class FakeLiveSession:
    def __init__(self, controller: server.KioskSessionController, messages: list[object]):
        self.controller = controller
        self.messages = messages
        self.tool_responses: list[object] = []
        self.realtime_inputs: list[object] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def receive(self):
        async def scripted_messages():
            for message in self.messages:
                if isinstance(message, BaseException):
                    raise message
                yield message
            self.controller._stop_event.set()

        return scripted_messages()

    async def send_tool_response(self, **kwargs) -> None:
        self.tool_responses.append(kwargs)

    async def send_realtime_input(self, **kwargs) -> None:
        self.realtime_inputs.append(kwargs)


class FakeAudioStream:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _live_message(
    *,
    input_text: str | None = None,
    output_text: str | None = None,
    interrupted: bool = False,
    turn_complete: bool = False,
    tool_call: object | None = None,
    go_away: object | None = None,
    session_resumption_update: object | None = None,
):
    return SimpleNamespace(
        server_content=SimpleNamespace(
            interrupted=interrupted,
            input_transcription=SimpleNamespace(text=input_text) if input_text else None,
            output_transcription=SimpleNamespace(text=output_text) if output_text else None,
            turn_complete=turn_complete,
            model_turn=None,
        ),
        tool_call=tool_call,
        go_away=go_away,
        session_resumption_update=session_resumption_update,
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
    session = type("FakeSession", (), {"send_client_content": AsyncMock()})()
    controller._active_session = session

    result = asyncio.run(controller.set_language("Hindi"))

    session.send_client_content.assert_not_awaited()
    assert result["update_pending"] is True
    assert controller._refresh_on_idle is True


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
    assert "Create my slip" in client.get("/").text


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
                input_text="Mera naam Aryan hai, mujhe naam change karwana hai"
            ),
            _live_message(output_text="मैं आपके नाम बदलने के लिए एक हैंडऑफ़ स्लिप बना"),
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
    assert controller.latest_slip["visitor_name"] == "Aryan"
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
