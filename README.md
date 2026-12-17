# ShaktiSaathi Desk — SaralBranch Voice

A gentle, senior-friendly voice banking kiosk powered by **FastAPI** and **Gemini Live** (default model: `gemini-3.8-live`), with local PII/OTP masking, scam alerts, ambient noise adaptation, and printable counter handoff slips.

## Supported Languages
- **Hindi** (`हिंदी`)
- **Hinglish** (default)
- **English**

## Requirements
- **Python 3.10+** (tested on Python 3.14; works on Python 3.10 through 3.14)
- A working microphone and speaker/headphones (PortAudio / `sounddevice`)
- A Google Gemini API key (`GEMINI_API_KEY`)

## Setup

1. **Create and activate a virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate   # macOS / Linux
   # On Windows (PowerShell): venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   For running tests:
   ```bash
   pip install -r requirements-dev.txt
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set `GEMINI_API_KEY=your_actual_key`.
   Optional settings in `.env`:
   - `ALLOWED_ORIGINS`: comma-separated extra origins if needed (default empty; `localhost` and `127.0.0.1` on the served port are always allowed)
   - `KIOSK_ADMIN_TOKEN`: optional secret token required on `POST /api/start`, `POST /api/stop`, and `GET /api/debug/last-events`
   - `GEMINI_MODEL`: Live model name (default `gemini-3.8-live`)
   - `KIOSK_IDLE_TIMEOUT_SECONDS`: idle reset timeout in seconds (default `90`)
   - `KIOSK_OUTPUT_CHUNK_FRAMES`: speaker output block size in frames (default `2048`)
   - `KIOSK_OUTPUT_LATENCY`: sounddevice latency hint, `low` or `high` (default `low`)
   - `KIOSK_PREBUFFER_MS`: output jitter prebuffer in milliseconds (default `150`)
   - `KIOSK_ECHO_GUARD_TAIL_MS`: keep mic input closed after playback ends (default `600`)
   - `KIOSK_END_OF_SPEECH_SILENCE_MS`: VAD silence needed to end a turn (default `1000`)
   - `KIOSK_END_OF_SPEECH_SENSITIVITY` and `KIOSK_START_OF_SPEECH_SENSITIVITY`: `LOW` or `HIGH` (both default `LOW`)
   - `KIOSK_PREFIX_PADDING_MS`: audio retained before speech detection (default `300`)

## Microphone Permissions
- **macOS**: *System Settings → Privacy & Security → Microphone* — allow your terminal app (Terminal / iTerm2 / VS Code).
- **Windows**: *Settings → Privacy & security → Microphone* — enable *Microphone access* and *Let desktop apps access your microphone*.
- **Linux**: Ensure PortAudio (`libportaudio2`) is installed and your user is in the `audio` group or PulseAudio/PipeWire is running.

## Running the Kiosk

Start the local server (bound to `127.0.0.1` by default for kiosk security):
```bash
uvicorn server:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.

To switch back to the previous model for comparison, set `GEMINI_MODEL=gemini-2.5-flash-native-audio-latest` in `.env`, then restart the server.
The startup log and the **Live Model** field in Edge Telemetry show which model is active.

> To expose on a local branch network (only if required), pass `--host 0.0.0.0` and add the kiosk URL to `ALLOWED_ORIGINS` in `.env`.

## Running Tests
```bash
pytest
```

## Troubleshooting voice issues

Open **Edge Telemetry & Pipeline → Debug → Load last 50 events** to see recent Live session events. The endpoint is restricted to localhost; if `KIOSK_ADMIN_TOKEN` is configured, use that token when querying it directly:

```bash
curl -H "Authorization: Bearer <KIOSK_ADMIN_TOKEN>" http://127.0.0.1:8000/api/debug/last-events
```

When reporting a failed voice turn, copy the terminal lines from a few seconds before the utterance through the result, especially `EVENT interrupted`, `EVENT turn_complete`, `EVENT tool_call received`, `Tool call from model`, `Slip tool result`, `EVENT go_away`, and any `Gemini API error`/reconnect lines. Include the configured model shown at startup or in **Live Model** telemetry. In the Debug event list, include `visitor_voice_activity_end`, `system_note_queued`, and `client_content_note_sent` entries if present. Transcript-finished events can mark individual text segments; they do not necessarily mean the visitor has finished speaking. Include the approximate time and whether a slip/token appeared. The diagnostic event list omits transcript text and visitor names. Never copy `.env`, API keys, admin tokens, or unredacted visitor details.

### Echo and turn-taking

The server discards microphone frames while Gemini audio is arriving, buffered, playing, and for the configured tail after playback ends. Frames captured during that interval are not replayed later. Use headphones, or place the speaker far from the microphone; the kiosk also shows this reminder below **Start**.

To extend or shorten the post-playback guard, set `KIOSK_ECHO_GUARD_TAIL_MS` in `.env` (for example, `800`) and restart the server. To give visitors longer pauses, adjust `KIOSK_END_OF_SPEECH_SILENCE_MS` in `.env` (default `1000`, recommended range `900`–`1200` ms). `KIOSK_START_OF_SPEECH_SENSITIVITY=LOW` filters less-certain starts, and `KIOSK_PREFIX_PADDING_MS` (default `300`) preserves the first syllable. Restart the server after changing these values. Longer silence detection can increase response latency.

If speech is cut off too late or early, include the configured VAD silence and sensitivity values when reporting it. If speaker output crackles, report the output chunk size and latency setting; the output jitter prebuffer remains enabled to reduce underruns.

## 2-Minute Demo Script
1. **Start & Language**: Open `http://127.0.0.1:8000`, keep **Hinglish** (or switch to **Hindi** / **English**), and click **Bolna Shuru Karein (Start Session)**.
2. **Banking Term Explanation**: Ask *"FD aur RD mein kya farak hai?"* — ShaktiSaathi replies slowly in 1–2 short sentences using `explain_banking_term`.
3. **OTP/PII Safety Shield**: Say *"Mera OTP 4821 hai"* — notice the transcript immediately masks `4821` to `XXXX-XXXX`, triggers the red **Safety Alert** banner, and increments the **OTP Shield** counter. Mentioning *"5000 rupaye jama karne hain"* does **not** trigger a false positive.
4. **Counter Handoff Slip**: Say *"Mujhe apna date of birth change karwana hai, mera naam Asha hai"* — the right-hand **Warm Desk Briefing Slip** updates with a daily token (`B-001`), **Counter 4**, and the DOB-change document checklist.
5. **Print & New Visitor**: Click **Print Slip** to preview the 80mm thermal receipt layout, then click **New Visitor** to reset the kiosk for the next customer.

## Folder Structure
```
saralbranch-voice/
├── server.py            # FastAPI server, WebSocket bridge, Origin/auth guards, session lifecycle
├── voice_kiosk.py       # Gemini Live system instruction & CLI audio constants
├── branch_tools.py      # Service routing, banking term explanations, SQLite slip/token storage
├── safety_guard.py      # Local PII masking & Hindi/English/Hinglish scam keyword detection
├── static/
│   └── index.html       # Senior-accessible kiosk UI, thermal print CSS, accessibility & idle controls
├── tests/               # Pytest unit & API test suite
├── requirements.txt     # Pinned runtime dependencies
├── requirements-dev.txt # Development/test dependencies (pytest)
├── .env.example         # Template environment configuration
└── README.md
```

## Known Limits
- Audio capture/playback uses `sounddevice` on the host machine running `server.py` (designed for a single-desk branch kiosk).
- Requires an active internet connection for Gemini Live API calls using the configured `GEMINI_MODEL`.
- SQLite (`slips.db`) is local to the kiosk machine and intended for single-branch desk operation.
