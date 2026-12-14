"""Branch helper tools for the ShaktiSaathi Desk voice assistant."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "slips.db"
_DB_LOCK = threading.Lock()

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
    "fd": (
        "FD (फिक्स्ड डिपॉज़िट) में आप एक तय समय के लिए एकमुश्त पैसा जमा करते हैं "
        "और उस पर ज़्यादा ब्याज मिलता है।"
    ),
    "rd": (
        "RD (रिकरिंग डिपॉज़िट) में आप हर महीने थोड़ी-थोड़ी तय रकम जमा करके "
        "ब्याज के साथ बचत कर सकते हैं।"
    ),
    "ifsc": (
        "IFSC एक 11 अक्षर-अंकों का कोड होता है जो पैसे ट्रांसफर करते समय आपकी "
        "बैंक शाखा की पहचान करता है।"
    ),
    "cheque": (
        "चेक एक लिखित आदेश है जिससे आप अपने खाते से किसी व्यक्ति या संस्था को "
        "तय रकम दे सकते हैं।"
    ),
}

SUPPORTED_LANGUAGES = ("Hindi", "Hinglish", "English")

COUNTER_LABELS: dict[str, dict[str, str]] = {
    "Counter 1": {"Hindi": "काउंटर 1", "Hinglish": "Counter 1 (काउंटर 1)", "English": "Counter 1"},
    "Counter 2": {"Hindi": "काउंटर 2", "Hinglish": "Counter 2 (काउंटर 2)", "English": "Counter 2"},
    "Counter 3": {"Hindi": "काउंटर 3", "Hinglish": "Counter 3 (काउंटर 3)", "English": "Counter 3"},
    "Counter 4": {"Hindi": "काउंटर 4", "Hinglish": "Counter 4 (काउंटर 4)", "English": "Counter 4"},
    "Counter 5": {"Hindi": "काउंटर 5", "Hinglish": "Counter 5 (काउंटर 5)", "English": "Counter 5"},
    "Counter 6": {"Hindi": "काउंटर 6", "Hinglish": "Counter 6 (काउंटर 6)", "English": "Counter 6"},
    "Help Desk": {"Hindi": "सहायता डेस्क", "Hinglish": "Help Desk (सहायता डेस्क)", "English": "Help Desk"},
}


def _normalize_lang(language: str | None) -> str:
    if not language:
        return "Hinglish"
    cleaned = language.strip().title()
    return cleaned if cleaned in SUPPORTED_LANGUAGES else "Hinglish"


def _localize_counter(counter_key: str, lang: str) -> str:
    labels = COUNTER_LABELS.get(counter_key)
    if labels:
        return labels[lang]
    return counter_key


def _localize_docs(docs: list[dict[str, str]], lang: str) -> list[str]:
    return [doc.get(lang) or doc["English"] for doc in docs]


SERVICE_ALIASES: dict[str, str] = {
    "loan": "loan-enquiry",
    "loan-inquiry": "loan-enquiry",
    "cheque": "cheque-book",
    "check-book": "cheque-book",
    "new-account": "account-opening",
    "lost-card": "lost-card-or-passbook",
    "stolen-card": "lost-card-or-passbook",
    "lost-passbook": "lost-card-or-passbook",
    "lost-or-stolen": "lost-card-or-passbook",
    "date-of-birth-change": "dob-name-change",
    "dob-change": "dob-name-change",
    "name-change": "dob-name-change",
    "fd": "fd-rd",
    "rd": "fd-rd",
    "fixed-deposit": "fd-rd",
    "recurring-deposit": "fd-rd",
    "general": "general-enquiry",
    "enquiry": "general-enquiry",
}

SERVICE_ROUTING: dict[str, dict[str, Any]] = {
    "passbook": {
        "counter": "Counter 1",
        "description": {
            "Hindi": "पासबुक प्रिंटिंग और प्रविष्टि अद्यतन",
            "Hinglish": "Passbook printing aur entry update",
            "English": "Passbook printing and entry update",
        },
        "required_documents": [
            {"Hindi": "पासबुक", "Hinglish": "Passbook (पासबुक)", "English": "Passbook"},
            {
                "Hindi": "मान्य फोटो पहचान पत्र (आधार / पैन / वोटर आईडी)",
                "Hinglish": "Valid Photo ID (Aadhaar / PAN / Voter ID)",
                "English": "Valid Photo ID (Aadhaar / PAN / Voter ID)",
            },
        ],
    },
    "deposit": {
        "counter": "Counter 2",
        "description": {
            "Hindi": "नकद या चेक जमा",
            "Hinglish": "Cash ya cheque deposit",
            "English": "Cash or cheque deposit",
        },
        "required_documents": [
            {"Hindi": "जमा पर्ची", "Hinglish": "Deposit Slip (जमा पर्ची)", "English": "Deposit Slip"},
            {"Hindi": "नकद या चेक", "Hinglish": "Cash or Cheque (नकद या चेक)", "English": "Cash or Cheque"},
            {
                "Hindi": "पैन कार्ड (यदि ₹50,000 या अधिक नकद जमा हो)",
                "Hinglish": "PAN Card (₹50,000+ cash deposit par)",
                "English": "PAN Card (if cash deposit is ₹50,000 or more)",
            },
        ],
    },
    "cheque-book": {
        "counter": "Counter 2",
        "description": {
            "Hindi": "नई चेक बुक अनुरोध",
            "Hinglish": "Nayi cheque book request",
            "English": "New cheque book request",
        },
        "required_documents": [
            {"Hindi": "पासबुक", "Hinglish": "Passbook (पासबुक)", "English": "Passbook"},
            {
                "Hindi": "चेक बुक आवेदन पर्ची (या पुरानी चेक बुक की रिक्वेस्ट स्लिप)",
                "Hinglish": "Cheque Book Request Slip",
                "English": "Cheque Book Request Slip",
            },
            {
                "Hindi": "मान्य फोटो पहचान पत्र (आधार / पैन)",
                "Hinglish": "Valid Photo ID (Aadhaar / PAN)",
                "English": "Valid Photo ID (Aadhaar / PAN)",
            },
        ],
    },
    "auto-debit": {
        "counter": "Counter 3",
        "description": {
            "Hindi": "ऑटो-डेबिट / मैंडेट सहायता",
            "Hinglish": "Auto-debit aur mandate assistance",
            "English": "Auto-debit and mandate assistance",
        },
        "required_documents": [
            {
                "Hindi": "पासबुक या खाता संख्या",
                "Hinglish": "Passbook ya Account Number (खाता संख्या)",
                "English": "Passbook or Account Number",
            },
            {
                "Hindi": "मान्य फोटो पहचान पत्र (आधार / पैन)",
                "Hinglish": "Valid Photo ID (Aadhaar / PAN)",
                "English": "Valid Photo ID (Aadhaar / PAN)",
            },
            {
                "Hindi": "मैंडेट / बिल संदर्भ विवरण (यदि उपलब्ध हो)",
                "Hinglish": "Mandate / Bill Reference Details (agar uplabdh ho)",
                "English": "Mandate / Bill Reference Details (if available)",
            },
        ],
    },
    "kyc": {
        "counter": "Counter 4",
        "description": {
            "Hindi": "खाता KYC अद्यतन",
            "Hinglish": "Account KYC update",
            "English": "Account KYC update",
        },
        "required_documents": [
            {"Hindi": "आधार कार्ड", "Hinglish": "Aadhaar Card (आधार कार्ड)", "English": "Aadhaar Card"},
            {"Hindi": "पैन कार्ड", "Hinglish": "PAN Card (पैन कार्ड)", "English": "PAN Card"},
            {
                "Hindi": "हाल की पासपोर्ट फोटो",
                "Hinglish": "Recent Passport-size Photo (हाल की फोटो)",
                "English": "Recent Passport-size Photo",
            },
            {"Hindi": "पासबुक", "Hinglish": "Passbook (पासबुक)", "English": "Passbook"},
        ],
    },
    "account-opening": {
        "counter": "Counter 4",
        "description": {
            "Hindi": "नया बैंक खाता खोलना",
            "Hinglish": "Naya bank account kholna",
            "English": "New bank account opening",
        },
        "required_documents": [
            {"Hindi": "आधार कार्ड", "Hinglish": "Aadhaar Card (आधार कार्ड)", "English": "Aadhaar Card"},
            {"Hindi": "पैन कार्ड या फॉर्म 60", "Hinglish": "PAN Card ya Form 60", "English": "PAN Card or Form 60"},
            {
                "Hindi": "2 हाल की पासपोर्ट फोटो",
                "Hinglish": "2 Recent Passport-size Photos",
                "English": "2 Recent Passport-size Photos",
            },
            {
                "Hindi": "खाता खोलने का आवेदन फॉर्म",
                "Hinglish": "Account Opening Application Form",
                "English": "Account Opening Application Form",
            },
        ],
    },
    "address-change": {
        "counter": "Counter 4",
        "description": {
            "Hindi": "पता बदलने का अनुरोध",
            "Hinglish": "Address change request",
            "English": "Address change request",
        },
        "required_documents": [
            {
                "Hindi": "नए पते का प्रमाण (आधार / बिजली बिल / राशन कार्ड)",
                "Hinglish": "New Address Proof (Aadhaar / Electricity Bill)",
                "English": "New Address Proof (Aadhaar / Utility Bill / Ration Card)",
            },
            {"Hindi": "पासबुक", "Hinglish": "Passbook (पासबुक)", "English": "Passbook"},
            {
                "Hindi": "पता संशोधन आवेदन पत्र",
                "Hinglish": "Address Change Application Form",
                "English": "Address Change Application Form",
            },
        ],
    },
    "dob-name-change": {
        "counter": "Counter 4",
        "description": {
            "Hindi": "जन्म तिथि या नाम सुधार",
            "Hinglish": "Date of Birth ya Name change",
            "English": "Date of birth or name change",
        },
        "required_documents": [
            {"Hindi": "आधार कार्ड", "Hinglish": "Aadhaar Card (आधार कार्ड)", "English": "Aadhaar Card"},
            {
                "Hindi": "पैन कार्ड या जन्म प्रमाण पत्र (या राजपत्रित प्रमाण)",
                "Hinglish": "PAN Card ya Birth Certificate",
                "English": "PAN Card or Birth Certificate",
            },
            {"Hindi": "पासबुक", "Hinglish": "Passbook (पासबुक)", "English": "Passbook"},
            {
                "Hindi": "खाता विवरण संशोधन आवेदन पत्र",
                "Hinglish": "Account Modification Application Form",
                "English": "Account Modification Application Form",
            },
        ],
    },
    "loan-enquiry": {
        "counter": "Counter 5",
        "description": {
            "Hindi": "ऋण (लोन) संबंधी जानकारी",
            "Hinglish": "Loan enquiry aur eligibility",
            "English": "Loan enquiry and eligibility",
        },
        "required_documents": [
            {
                "Hindi": "मान्य फोटो पहचान पत्र (आधार / पैन)",
                "Hinglish": "Valid Photo ID (Aadhaar / PAN)",
                "English": "Valid Photo ID (Aadhaar / PAN)",
            },
            {
                "Hindi": "आय / पेंशन प्रमाण या पिछले 6 महीने का बैंक स्टेटमेंट",
                "Hinglish": "Income / Pension Proof ya 6-month Bank Statement",
                "English": "Income / Pension Proof or 6-month Bank Statement",
            },
            {"Hindi": "पासबुक", "Hinglish": "Passbook (पासबुक)", "English": "Passbook"},
        ],
    },
    "fd-rd": {
        "counter": "Counter 5",
        "description": {
            "Hindi": "FD / RD खोलना या नवीनीकरण",
            "Hinglish": "FD / RD opening ya renewal",
            "English": "FD / RD opening or renewal",
        },
        "required_documents": [
            {"Hindi": "पासबुक", "Hinglish": "Passbook (पासबुक)", "English": "Passbook"},
            {"Hindi": "पैन कार्ड और आधार कार्ड", "Hinglish": "PAN Card aur Aadhaar Card", "English": "PAN Card and Aadhaar Card"},
            {
                "Hindi": "FD / RD आवेदन पत्र (नॉमिनी विवरण सहित)",
                "Hinglish": "FD / RD Application Form (nominee details ke saath)",
                "English": "FD / RD Application Form (with nominee details)",
            },
        ],
    },
    "lost-card-or-passbook": {
        "counter": "Counter 6",
        "description": {
            "Hindi": "खोए/चोरी हुए कार्ड या पासबुक को ब्लॉक व पुनः जारी करना",
            "Hinglish": "Lost/stolen card ya passbook block aur reissue",
            "English": "Lost/stolen card or passbook blocking and reissue",
        },
        "required_documents": [
            {
                "Hindi": "मान्य फोटो पहचान पत्र (आधार / पैन)",
                "Hinglish": "Valid Photo ID (Aadhaar / PAN)",
                "English": "Valid Photo ID (Aadhaar / PAN)",
            },
            {
                "Hindi": "गुमशुदगी रिपोर्ट / लिखित प्रार्थना पत्र (यदि उपलब्ध हो)",
                "Hinglish": "Lost Report / Written Application (agar uplabdh ho)",
                "English": "Lost Report / Written Application (if available)",
            },
            {
                "Hindi": "खाता संख्या विवरण",
                "Hinglish": "Account Number Details",
                "English": "Account Number Details",
            },
        ],
    },
    "general-enquiry": {
        "counter": "Help Desk",
        "description": {
            "Hindi": "सामान्य बैंक पूछताछ",
            "Hinglish": "General branch enquiry",
            "English": "General branch enquiry",
        },
        "required_documents": [
            {
                "Hindi": "मान्य फोटो पहचान पत्र (आधार / पैन)",
                "Hinglish": "Valid Photo ID (Aadhaar / PAN)",
                "English": "Valid Photo ID (Aadhaar / PAN)",
            },
            {"Hindi": "पासबुक", "Hinglish": "Passbook (पासबुक)", "English": "Passbook"},
        ],
    },
}

DEFAULT_ROUTING = SERVICE_ROUTING["general-enquiry"]


def _get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS slips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            token TEXT NOT NULL,
            visitor_name TEXT NOT NULL,
            service_type TEXT NOT NULL,
            counter TEXT NOT NULL,
            documents TEXT NOT NULL,
            issue_summary TEXT NOT NULL,
            language TEXT NOT NULL,
            created_at TEXT NOT NULL,
            session_id TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS token_counters (
            counter_date TEXT PRIMARY KEY,
            last_number INTEGER NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _next_daily_token(conn: sqlite3.Connection, today_str: str | None = None) -> str:
    day = today_str or date.today().isoformat()
    row = conn.execute(
        "SELECT last_number FROM token_counters WHERE counter_date = ?",
        (day,),
    ).fetchone()
    if row is None:
        next_num = 1
        conn.execute(
            "INSERT INTO token_counters (counter_date, last_number) VALUES (?, ?)",
            (day, next_num),
        )
    else:
        next_num = int(row["last_number"]) + 1
        conn.execute(
            "UPDATE token_counters SET last_number = ? WHERE counter_date = ?",
            (next_num, day),
        )
    return f"B-{next_num:03d}"


def get_latest_slip(session_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Return the most recent handoff slip for a given session_id, or None."""
    with _DB_LOCK:
        conn = _get_connection(db_path)
        try:
            row = conn.execute(
                """
                SELECT id, token, visitor_name, service_type, counter, documents,
                       issue_summary, language, created_at, session_id
                FROM slips
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        finally:
            conn.close()

    if row is None:
        return None

    return {
        "id": row["id"],
        "token": row["token"],
        "visitor_name": row["visitor_name"],
        "service_type": row["service_type"],
        "counter": row["counter"],
        "required_documents": json.loads(row["documents"]),
        "issue_summary": row["issue_summary"],
        "language": row["language"],
        "generated_at": row["created_at"],
        "session_id": row["session_id"],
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
        "mandate, neft, passbook, fd, rd, ifsc या cheque के बारे में पूछें।"
    )


def generate_handoff_slip(
    visitor_name: str,
    service_type: str,
    issue_summary: str,
    language: str = "Hinglish",
    session_id: str = "default",
) -> str:
    """Generate a branch counter handoff slip and persist it in SQLite.

    Args:
        visitor_name: Name of the visitor.
        service_type: Service category (passbook, auto-debit, deposit, or kyc).
        issue_summary: Brief summary of the visitor's request.
        language: Active kiosk language (Hindi, Hinglish, or English).
        session_id: Active kiosk session identifier.

    Returns:
        A JSON string containing the handoff slip details.
    """
    key = service_type.strip().lower().replace("_", "-").replace(" ", "-")
    key = SERVICE_ALIASES.get(key, key)
    routing = SERVICE_ROUTING.get(key, DEFAULT_ROUTING)
    if key not in SERVICE_ROUTING:
        key = "general-enquiry"

    lang = _normalize_lang(language)
    sess = session_id.strip() if session_id else "default"
    created_at = datetime.now(timezone.utc).isoformat()
    counter = _localize_counter(routing["counter"], lang)
    docs = _localize_docs(routing["required_documents"], lang)

    with _DB_LOCK:
        conn = _get_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            token = _next_daily_token(conn)
            cursor = conn.execute(
                """
                INSERT INTO slips (
                    token, visitor_name, service_type, counter, documents,
                    issue_summary, language, created_at, session_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    token,
                    visitor_name.strip(),
                    key,
                    counter,
                    json.dumps(docs, ensure_ascii=False),
                    issue_summary.strip(),
                    lang,
                    created_at,
                    sess,
                ),
            )
            conn.commit()
            slip_id = cursor.lastrowid
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    slip = {
        "id": slip_id,
        "token": token,
        "visitor_name": visitor_name.strip(),
        "service_type": key,
        "counter": counter,
        "required_documents": docs,
        "issue_summary": issue_summary.strip(),
        "language": lang,
        "generated_at": created_at,
        "session_id": sess,
    }

    return json.dumps(slip, ensure_ascii=False, indent=2)
