"""Tests for server.py API validation, origin checks, admin token, and readiness."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import pytest

import branch_tools
import server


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


def test_origin_rejection_post_and_websocket(client: TestClient) -> None:
    bad = client.post(
        "/api/language",
        json={"language": "Hindi"},
        headers={"Origin": "https://evil.example"},
    )
    assert bad.status_code == 403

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
