"""Branch helper tools for the ShaktiSaathi Desk voice assistant."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

HANDOFF_SLIP_PATH = Path(__file__).resolve().parent / "latest_handoff_slip.json"

TERM_EXPLANATIONS: dict[str, str] = {
    "kyc": (
        "KYC का मतलब है बैंक में अपनी पहचान और पते के कागज़ जमा करके खाते को "
        "पक्का करना।"
    ),
    "auto-debit": (
        "ऑटो-डेबिट में आपके तय दिन पर बिल या किस्त की रकम आपके खाते से अपने-आप "
        "कट जाती है।"
    ),
    "mandate": (
        "मैंडेट आपकी वह मंज़ूरी है जिससे किसी तय काम के लिए आपके खाते से अपने-आप "
        "पैसे कट सकते हैं।"
    ),
    "neft": (
        "NEFT एक सुरक्षित तरीका है जिससे आप एक बैंक खाते से दूसरे बैंक खाते में "
        "पैसे भेज सकते हैं।"
    ),
    "passbook": (
        "पासबुक वह छोटी किताब है जिसमें आपके खाते में आए और निकाले गए सभी पैसों "
        "का हिसाब लिखा होता है।"
    ),
}

SERVICE_ROUTING: dict[str, dict[str, Any]] = {
    "passbook": {
        "counter": "Counter 1",
        "required_documents": [
            "Passbook (पासबुक)",
            "Valid Photo ID (Aadhaar / PAN / Voter ID)",
        ],
    },
    "deposit": {
        "counter": "Counter 2",
        "required_documents": [
            "Deposit Slip (जमा पर्ची)",
            "Cash or Cheque (नकद या चेक)",
            "PAN Card (if cash deposit is ₹50,000 or more)",
        ],
    },
    "auto-debit": {
        "counter": "Counter 3",
        "required_documents": [
            "Passbook or Account Number (खाता संख्या)",
            "Valid Photo ID (Aadhaar / PAN)",
            "Mandate / Bill Reference Details (यदि उपलब्ध हो)",
        ],
    },
    "kyc": {
        "counter": "Counter 4",
        "required_documents": [
            "Aadhaar Card (आधार कार्ड)",
            "PAN Card (पैन कार्ड)",
            "Recent Passport-size Photo (हाल की पासपोर्ट फोटो)",
            "Passbook (पासबुक)",
        ],
    },
}


def explain_banking_term(term: str) -> str:
    """Return a 1-sentence plain Hindi explanation for a common banking term.

    Args:
        term: Banking term such as kyc, auto-debit, mandate, neft, or passbook.

    Returns:
        A single-sentence plain Hindi explanation.
    """
    key = term.strip().lower().replace("_", "-").replace(" ", "-")
    explanation = TERM_EXPLANATIONS.get(key)
    if explanation:
        return explanation
    return (
        "माफ़ कीजिए, यह शब्द मेरी सूची में नहीं है; कृपया kyc, auto-debit, "
        "mandate, neft या passbook के बारे में पूछें।"
    )


def generate_handoff_slip(
    visitor_name: str,
    service_type: str,
    issue_summary: str,
) -> str:
    """Generate a branch counter handoff slip and save it as JSON.

    Args:
        visitor_name: Name of the visitor.
        service_type: Service category (passbook, auto-debit, deposit, or kyc).
        issue_summary: Brief summary of the visitor's request.

    Returns:
        A JSON string containing the handoff slip details.
    """
    key = service_type.strip().lower().replace("_", "-").replace(" ", "-")
    routing = SERVICE_ROUTING.get(
        key,
        {
            "counter": "Help Desk",
            "required_documents": [
                "Valid Photo ID (Aadhaar / PAN)",
                "Passbook (पासबुक)",
            ],
        },
    )

    slip = {
        "visitor_name": visitor_name.strip(),
        "service_type": key,
        "counter": routing["counter"],
        "required_documents": routing["required_documents"],
        "issue_summary": issue_summary.strip(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    slip_json = json.dumps(slip, ensure_ascii=False, indent=2)
    HANDOFF_SLIP_PATH.write_text(slip_json + "\n", encoding="utf-8")
    return slip_json
