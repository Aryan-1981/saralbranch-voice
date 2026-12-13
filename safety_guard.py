"""Local PII masking and scam/sensitive keyword guardrail for ShaktiSaathi Desk."""

from __future__ import annotations

import re

MASK_TOKEN = "XXXX-XXXX"

# Order matters: match longest digit groups first so card/Aadhaar numbers
# are masked as a single token rather than partially matched as OTPs.
_CARD_PATTERN = re.compile(
    r"(?<!\d)(?:\d[ -]?){12,15}\d(?!\d)"
)
_AADHAAR_PATTERN = re.compile(
    r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)"
)
_OTP_PATTERN = re.compile(
    r"(?<!\d)\d{4,6}(?!\d)"
)

_SENSITIVE_LATIN_PATTERN = re.compile(
    r"\b(?:otp|pin|cvv|password)\b",
    re.IGNORECASE,
)
_SENSITIVE_HINDI_KEYWORDS = ("ओटीपी", "पिन", "पासवर्ड")

pii_masked_count: int = 0
scam_alerts_count: int = 0


def get_counters() -> dict[str, int]:
    """Return cumulative guardrail counters."""
    return {
        "pii_masked": pii_masked_count,
        "scam_alerts": scam_alerts_count,
    }


def reset_counters() -> None:
    """Reset cumulative guardrail counters."""
    global pii_masked_count, scam_alerts_count
    pii_masked_count = 0
    scam_alerts_count = 0


def sanitize_transcript(
    text: str,
    *,
    count_events: bool = True,
) -> tuple[str, bool, str]:
    """Mask sensitive numbers and detect scam/sensitive keywords in text.

    Args:
        text: Raw visitor or assistant transcript text.
        count_events: Whether to increment cumulative guardrail counters.

    Returns:
        A tuple of (masked_text, alert_triggered, warning_message).
    """
    global pii_masked_count, scam_alerts_count

    if not text:
        return "", False, ""

    masked = text
    pii_found = False

    def _mask(pattern: re.Pattern[str], value: str) -> tuple[str, bool]:
        replaced, count = pattern.subn(MASK_TOKEN, value)
        return replaced, count > 0

    for pattern in (_CARD_PATTERN, _AADHAAR_PATTERN, _OTP_PATTERN):
        masked, matched = _mask(pattern, masked)
        if matched:
            pii_found = True

    keyword_found = bool(_SENSITIVE_LATIN_PATTERN.search(text)) or any(
        kw in text for kw in _SENSITIVE_HINDI_KEYWORDS
    )

    if not pii_found and not keyword_found:
        return masked, False, ""

    if count_events:
        if pii_found:
            pii_masked_count += 1
        scam_alerts_count += 1

    if pii_found and keyword_found:
        warning = (
            "सावधान! कृपया OTP, PIN, CVV, पासवर्ड, आधार या कार्ड नंबर किसी के साथ साझा न करें। "
            "Sensitive details detected and masked locally."
        )
    elif pii_found:
        warning = (
            "सुरक्षा सूचना: संवेदनशील नंबर (OTP/आधार/कार्ड) को यहाँ सुरक्षित रूप से छिपा दिया गया है। "
            "Never share private numbers aloud."
        )
    else:
        warning = (
            "सावधान! बैंक कर्मचारी कभी भी आपका OTP, PIN, CVV या पासवर्ड नहीं माँगते। "
            "Please do not share confidential banking secrets."
        )

    return masked, True, warning
