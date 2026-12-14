"""Tests for branch_tools.py routing, daily tokens, languages, and SQLite concurrency."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path

import pytest

import branch_tools


@pytest.fixture()
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_file = tmp_path / "slips.db"
    monkeypatch.setattr(branch_tools, "DB_PATH", db_file)
    return db_file


def test_token_increments_and_resets_daily(temp_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Day1(date):
        @classmethod
        def today(cls) -> date:
            return cls(2026, 12, 14)

    class Day2(date):
        @classmethod
        def today(cls) -> date:
            return cls(2026, 12, 15)

    monkeypatch.setattr(branch_tools, "date", Day1)
    s1 = json.loads(branch_tools.generate_handoff_slip("Asha", "passbook", "Update", session_id="s1"))
    s2 = json.loads(branch_tools.generate_handoff_slip("Ramesh", "deposit", "Cash", session_id="s2"))
    assert s1["token"] == "B-001"
    assert s2["token"] == "B-002"

    monkeypatch.setattr(branch_tools, "date", Day2)
    s3 = json.loads(branch_tools.generate_handoff_slip("Meera", "kyc", "KYC", session_id="s3"))
    assert s3["token"] == "B-001"


def test_dob_change_has_distinct_documents(temp_db: Path) -> None:
    slip = json.loads(
        branch_tools.generate_handoff_slip(
            "Asha",
            "Date of Birth Change",
            "Correct DOB in account",
            language="English",
            session_id="dob-sess",
        )
    )
    assert slip["service_type"] == "dob-name-change"
    assert slip["counter"] == "Counter 4"
    docs_joined = " ".join(slip["required_documents"])
    assert "Birth Certificate" in docs_joined
    assert "Application Form" in docs_joined


def test_language_aware_slips(temp_db: Path) -> None:
    hi = json.loads(
        branch_tools.generate_handoff_slip("Sita", "passbook", "प्रिंट", language="Hindi", session_id="hi")
    )
    en = json.loads(
        branch_tools.generate_handoff_slip("Sita", "passbook", "Print", language="English", session_id="en")
    )
    assert hi["counter"] == "काउंटर 1"
    assert hi["required_documents"][0] == "पासबुक"
    assert en["counter"] == "Counter 1"
    assert en["required_documents"][0] == "Passbook"


def test_unknown_service_falls_back_to_help_desk(temp_db: Path) -> None:
    slip = json.loads(
        branch_tools.generate_handoff_slip("Mohan", "unknown-request", "Help", language="English", session_id="u1")
    )
    assert slip["service_type"] == "general-enquiry"
    assert slip["counter"] == "Help Desk"


def test_concurrent_slip_creation_and_per_session_lookup(temp_db: Path) -> None:
    def _create(i: int) -> dict:
        return json.loads(
            branch_tools.generate_handoff_slip(
                f"Visitor {i}",
                "loan-enquiry",
                f"Loan {i}",
                language="Hinglish",
                session_id=f"sess-{i}",
            )
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_create, range(12)))

    tokens = {r["token"] for r in results}
    assert len(tokens) == 12

    latest_0 = branch_tools.get_latest_slip("sess-0")
    latest_5 = branch_tools.get_latest_slip("sess-5")
    assert latest_0 is not None and latest_0["visitor_name"] == "Visitor 0"
    assert latest_5 is not None and latest_5["visitor_name"] == "Visitor 5"
    assert branch_tools.get_latest_slip("nonexistent") is None


def test_new_banking_terms() -> None:
    for term in ("fd", "rd", "ifsc", "cheque"):
        ans = branch_tools.explain_banking_term(term)
        assert "माफ़ कीजिए" not in ans
