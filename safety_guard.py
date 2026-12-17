"""Local PII masking and scam/sensitive keyword guardrail for ShaktiSaathi Desk."""

from __future__ import annotations

import re

MASK_TOKEN = "XXXX-XXXX"

# Order matters: match longest digit groups first so card/Aadhaar numbers
# are masked as a single token rather than partially matched as short numbers.
_CARD_PATTERN = re.compile(
    r"(?<!\d)(?:\d[ -]?){12,15}\d(?!\d)"
)
_AADHAAR_PATTERN = re.compile(
    r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)"
)
# Short secrets (OTP/PIN/CVV): 4-8 digits in total, optionally spoken in groups
# such as "482 193" or "4 8 2 1". The digit total is checked in the callback.
_SHORT_SECRET_NUMBER_PATTERN = re.compile(
    r"(?<!\d)(?:\d{4,8}|\d{1,4}(?:[ -]\d{1,4}){1,3})(?!\d)"
)
# Indian postal PIN codes are 6 digits and are not secrets.
_POSTAL_PIN_PATTERN = re.compile(
    r"pin[- ]?code|पिन[- ]?कोड|postal[- ]?code",
    re.IGNORECASE,
)

_SENSITIVE_LATIN_PATTERN = re.compile(
    r"(?<![a-zA-Z])(?:"
    r"o\.?\s*t\.?\s*p\.?"
    r"|one[- ]time[- ]password"
    r"|pin[- ]?code|atm[- ]?pin|upi[- ]?pin|m[- ]?pin|t[- ]?pin|p\.?\s*i\.?\s*n\.?|pin"
    r"|c\.?\s*v\.?\s*v\.?2?"
    r"|pa+s+w+o+r+d|pass[- ]?code|pass[- ]?word"
    r"|secret[- ]?code|security[- ]?code|verification[- ]?code"
    r")(?![a-zA-Z])",
    re.IGNORECASE,
)

_SENSITIVE_HINDI_KEYWORDS = (
    "ओटीपी",
    "ओ.टी.पी",
    "पिन",
    "एटीएम पिन",
    "यूपीआई पिन",
    "एमपिन",
    "पासवर्ड",
    "पासकोड",
    "सीवीवी",
    "सी.वी.वी",
    "गुप्त कोड",
    "गुप्त नंबर",
)

_SPOKEN_DIGIT_WORDS = (
    "zero|one|two|three|four|five|six|seven|eight|nine|"
    "shunya|ek|do|teen|char|paanch|panch|chhe|che|saat|aath|nau"
)
_SPOKEN_SECRET_PATTERN = re.compile(
    rf"(?<![a-zA-Z])(?:{_SPOKEN_DIGIT_WORDS})(?:[\s,-]+(?:{_SPOKEN_DIGIT_WORDS})){{3,7}}(?![a-zA-Z])",
    re.IGNORECASE,
)

_CONTEXT_WINDOW_WORDS = 5
_WORD_TOKEN_PATTERN = re.compile(r"[^\s,;:!?()\[\]{}\"']+")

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


def _has_six_digit_number(text: str) -> bool:
    return any(
        sum(ch.isdigit() for ch in m.group(0)) == 6
        for m in _SHORT_SECRET_NUMBER_PATTERN.finditer(text)
    )


def _strip_postal_pin_phrases(text: str, *, has_six_digits: bool) -> str:
    """Drop "pin code" style phrases when a 6-digit (postal) number is involved."""
    if not has_six_digits:
        return text
    return _POSTAL_PIN_PATTERN.sub(" ", text)


def _has_sensitive_keyword(text: str) -> bool:
    if _SENSITIVE_LATIN_PATTERN.search(text):
        return True
    return any(kw in text for kw in _SENSITIVE_HINDI_KEYWORDS)


def _keyword_near_span(
    text: str,
    start: int,
    end: int,
    window_words: int = _CONTEXT_WINDOW_WORDS,
    *,
    postal_number: bool = False,
) -> bool:
    """Return True if a sensitive keyword appears within `window_words` before or after [start:end].

    When `postal_number` is True, "pin code" wording is ignored because a
    6-digit number after it is a postal PIN code, not a secret.
    """
    before_tokens = _WORD_TOKEN_PATTERN.findall(text[:start])
    after_tokens = _WORD_TOKEN_PATTERN.findall(text[end:])
    before_window = _strip_postal_pin_phrases(
        " ".join(before_tokens[-window_words:]), has_six_digits=postal_number
    )
    after_window = _strip_postal_pin_phrases(
        " ".join(after_tokens[:window_words]), has_six_digits=postal_number
    )
    return _has_sensitive_keyword(before_window) or _has_sensitive_keyword(after_window)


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

    for pattern in (_CARD_PATTERN, _AADHAAR_PATTERN):
        masked, count = pattern.subn(MASK_TOKEN, masked)
        if count > 0:
            pii_found = True

    def _replace_short_if_contextual(match: re.Match[str]) -> str:
        nonlocal pii_found
        digit_count = sum(ch.isdigit() for ch in match.group(0))
        if match.re is _SHORT_SECRET_NUMBER_PATTERN and not 4 <= digit_count <= 8:
            return match.group(0)
        postal = digit_count == 6 and match.re is _SHORT_SECRET_NUMBER_PATTERN
        if _keyword_near_span(
            masked, match.start(), match.end(), postal_number=postal
        ):
            pii_found = True
            return MASK_TOKEN
        return match.group(0)

    masked = _SHORT_SECRET_NUMBER_PATTERN.sub(_replace_short_if_contextual, masked)
    masked = _SPOKEN_SECRET_PATTERN.sub(_replace_short_if_contextual, masked)

    keyword_found = _has_sensitive_keyword(
        _strip_postal_pin_phrases(
            text, has_six_digits=_has_six_digit_number(text)
        )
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
