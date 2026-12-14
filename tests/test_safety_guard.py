"""Tests for safety_guard.py PII masking and scam keyword detection."""

from __future__ import annotations

import pytest

from safety_guard import MASK_TOKEN, get_counters, reset_counters, sanitize_transcript


@pytest.fixture(autouse=True)
def _clean_counters():
    reset_counters()
    yield
    reset_counters()


@pytest.mark.parametrize(
    "text",
    [
        "Mujhe 5000 rupaye jama karne hain",
        "Meri pension 12500 aati hai har mahine",
        "Mera janam 1990 mein hua tha",
        "Aaj ki date 14-12-2026 hai",
        "Mera phone number 9876543210 hai",
    ],
)
def test_non_sensitive_numbers_not_masked(text: str) -> None:
    masked, alert, warning = sanitize_transcript(text)
    assert masked == text
    assert alert is False
    assert warning == ""
    assert get_counters() == {"pii_masked": 0, "scam_alerts": 0}


def test_aadhaar_and_card_always_masked() -> None:
    masked_aadhaar, alert_a, _ = sanitize_transcript("Mera Aadhaar 1234 5678 9012 hai")
    assert alert_a is True
    assert MASK_TOKEN in masked_aadhaar
    assert "1234" not in masked_aadhaar

    masked_card, alert_c, _ = sanitize_transcript("Card 4111 2222 3333 4444")
    assert alert_c is True
    assert MASK_TOKEN in masked_card
    assert "4111" not in masked_card

    assert get_counters() == {"pii_masked": 2, "scam_alerts": 2}


@pytest.mark.parametrize(
    "text,secret",
    [
        ("OTP 4821", "4821"),
        ("मेरा ओटीपी 123456 है", "123456"),
        ("Mera o.t.p 998877 aaya hai", "998877"),
        ("My pin code is 4321", "4321"),
        ("Mera paasword 12345678 hai", "12345678"),
        ("सीवीवी 3214 मत बताओ", "3214"),
    ],
)
def test_contextual_otp_pin_cvv_password_masked(text: str, secret: str) -> None:
    masked, alert, warning = sanitize_transcript(text)
    assert alert is True
    assert MASK_TOKEN in masked
    assert secret not in masked
    assert warning != ""


def test_keyword_only_triggers_warning_without_pii_mask() -> None:
    text = "Kripya apna pin number batao"
    masked, alert, warning = sanitize_transcript(text)
    assert masked == text
    assert alert is True
    assert "OTP" in warning or "PIN" in warning
    assert get_counters() == {"pii_masked": 0, "scam_alerts": 1}


def test_count_events_false_does_not_increment() -> None:
    sanitize_transcript("OTP 4821", count_events=False)
    assert get_counters() == {"pii_masked": 0, "scam_alerts": 0}
