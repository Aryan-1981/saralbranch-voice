# ShaktiSaathi Desk — SaralBranch Voice Progress

## Language Scope
- [x] Remove Marathi/Tamil/Telugu support; restrict to Hindi, English, Hinglish only — Removed Marathi/Tamil/Telugu from `server.py`, `voice_kiosk.py`, and `static/index.html`, keeping Hindi, Hinglish, and English.

## Bug Fixes
- [x] B1: Fix PII filter false positives in `safety_guard.py` — Short 4–8 digit numbers (and spoken digit sequences) are only masked when an OTP/PIN/CVV/password keyword appears within 5 words; Aadhaar and card numbers remain always masked; normal amounts/years/dates/phone numbers are untouched.
- [x] B2: Expand Hindi, English, Hinglish keyword list in `safety_guard.py` — Added `o.t.p`, `pin code`, `paasword`, `सीवीवी`, `गुप्त कोड`, and related Hindi/English/Hinglish variants.
- [x] B3: Generate daily-resetting persisted token numbers (`B-001`, `B-002`, ...) and remove hardcoded `B-104` — Stored daily token counter in `slips.db` (`token_counters` table) in `branch_tools.py` and replaced hardcoded `B-104` with `—` in `static/index.html`.
- [x] B4: Replace `latest_handoff_slip.json` with SQLite `slips.db`, per-session latest slip, `.gitignore`, `GET /api/slips/latest` — Added `slips.db` persistence and `get_latest_slip` in `branch_tools.py`, per-session `session_id` and `GET /api/slips/latest` in `server.py`, updated `.gitignore`, and ran `git rm --cached latest_handoff_slip.json`.
- [x] B5: Validate language in `/api/start` and add `English` to `ALLOWED_LANGUAGES` and UI pills — Added `_normalize_language` helper in `server.py` and applied it in both `start()` and `set_language()`.
- [x] B6: Add Origin checks for WebSocket and `POST /api/*`, bind `127.0.0.1` by default, optional `KIOSK_ADMIN_TOKEN` — Added `origin_guard_middleware`, WebSocket origin check, `KIOSK_ADMIN_TOKEN` verification on `/api/start` and `/api/stop`, and `127.0.0.1` default uvicorn bind in `server.py`.
- [x] B7: Make slip counter names, document labels, and slip card labels language-aware (Hindi, English, Hinglish) — Added localized counter and document mappings in `branch_tools.py` and `SLIP_I18N` slip card labels in `static/index.html`.

## Features
- [x] F1: Add more services and issue-specific routing + banking term explanations + update `SYSTEM_INSTRUCTION` — Added loan-enquiry, cheque-book, account-opening, lost-card-or-passbook, address-change, dob-name-change, fd-rd, general-enquiry, aliases, and FD/RD/IFSC/cheque explanations in `branch_tools.py`, and updated `SYSTEM_INSTRUCTION` in `voice_kiosk.py`.
- [x] F2: Create `README.md` — Added `README.md` with Python 3.10+ setup, venv/pip instructions, `.env.example`, mic permissions, run command, 2-min demo script, folder structure, supported languages, and known limits.
- [x] F3: Create `.env.example` and add startup/start checks for `GEMINI_API_KEY` and input audio device — Created `.env.example` and added `check_kiosk_readiness()` in `server.py` (used on FastAPI lifespan startup and in `/api/start`).
- [x] F4: Add `requirements-dev.txt` with `pytest` and create `tests/` suite — Added `requirements-dev.txt` and `tests/test_safety_guard.py`, `tests/test_branch_tools.py`, `tests/test_server.py`; 31 tests passing.
- [x] F5: Pin versions in `requirements.txt` (Python 3.10+ compatible), add `.python-version`, verify `venv/` gitignored — Pinned all 7 runtime packages in `requirements.txt`, added `.python-version` (`3.10`), and verified `venv/` is gitignored.
- [x] F6: Add 80mm thermal-printer `@media print` layout in `static/index.html` — Updated `@media print` CSS for 80mm monospace thermal receipt formatting with large token, counter, checklist, and timestamp.
- [x] F7: Kiosk hardening: idle timeout with 10s warning, New Visitor button, fullscreen toggle, kiosk mode — Added `/api/reset` in `server.py` and idle timeout modal (10s warning), New Visitor reset, Fullscreen toggle, and Kiosk Lock mode in `static/index.html`.
- [x] F8: Fallbacks and bilingual error messages in UI + server-side logging — Added server-side exception logging and Hindi/English error messages in `server.py`, plus visible WebSocket reconnecting state and friendly fetch error handling in `static/index.html`.
- [x] F9: Accessibility for seniors: text size (A / A+ / A++), high-contrast, 48px+ tap targets, focus states, aria labels, localStorage persistence, WCAG AA — Added A/A+/A++ font scale, high-contrast theme, 48px+ tap targets, `:focus-visible` outlines, ARIA labels, Devanagari fonts, and `try/catch` `localStorage` persistence in `static/index.html`.

## Finish
- [x] Run full test suite and verify `uvicorn server:app` boots cleanly — 31/31 pytest tests passed (`0.40s`) and `uvicorn server:app --host 127.0.0.1 --port 8000` booted and served `GET /` and `GET /api/slips/latest` with HTTP 200.

## Voice Stability Fix
- [x] T1 — Confirmed with FakeLiveSession that a slip transcript plus `turn_complete` and no tool call leaves the slip absent; installed `live.py` warns that interleaving `send_client_content` and realtime input can cause unexpected results, exposes audio end-of-stream and separate generation/turn completion events, and defines VAD, resumption, and context-compression config fields.
- [x] T2 — Removed all mid-call `send_client_content`; language/noise changes now rebuild the system instruction and reconnect only when idle. Chosen because SDK `send_realtime_input(text=...)` is accepted by the generic method but its docs do not establish native-audio model support; pytest (41 passed) and local boot/HTTP checks passed.
- [x] T3 — Added Hindi/Hinglish/English name/service detection, fallback on slip intent/cutoff/end-of-turn and reconnect errors, shared 30-second per-session dedupe, origin-checked `POST /api/slip`, and visible name confirmation/Create my slip UI. Fake cutoff session, endpoint/origin/dedupe tests pass (43 total); server boot/HTTP checks pass.
- [x] T4 — Configured Live `session_resumption`, save/refresh `new_handle` only while resumable, reconnect from `go_away`, and clear handles on New Visitor; when a prior connection exists, add name/service/language summary and an explicit no-repeat-greeting instruction. SDK-schema/reconnect-context tests pass (45 total); boot/HTTP checks pass.
- [x] T5 — Set configurable VAD to 500 ms/high end sensitivity with 250 ms prefix padding; output uses configurable 2048-frame/low-latency playback and a 150 ms jitter prebuffer. Added an ~1.02 s mic ring buffer, post-turn flush, strict tool-call mic gate, and first-audio/end-of-speech telemetry. Fake audio tests verify ring flush and no tool-window audio (48 tests pass); server boot/HTTP checks pass.
- [x] T6 — Expanded `FakeLiveSession` to script transcripts, audio chunks, interruption, turn completion, tool calls, go-away, and APIError 1007. Verified fallback once, model-tool dedupe, reconnect context/resumption, no mid-call client content, no audio during tool wait, and post-turn ring flush; full pytest output: 51 passed. Server boot/HTTP checks pass.
- [x] T7 — Added a 50-entry per-visitor event ring, loopback-only `/api/debug/last-events` with optional admin-token enforcement, and collapsed UI debug panel. Records/logs omit transcript text, visitor names, and resumption handles; README now documents terminal lines to copy and audio/VAD tuning. Tests: 52 passed; local boot and HTTP checks pass.
- [x] T8 — Final review fixed combined audio/`turn_complete` ordering and stopped silence frames from blocking idle preference refreshes; follow-up fixed Hindi name extraction/name-change matching, gates only on actual Live VAD end (transcription-finished can mean a text segment), waits for in-flight audio sends, makes the selected language explicit for greetings, and records session-refresh reasons. Final pytest: 54 passed, compile/whitespace checks passed, and localhost `GET /` plus `/api/debug/last-events` returned HTTP 200. Task commits are kept separate on `fix-voice-stability`.

## Gemini 3.8 Live Migration
- [x] T1 — Centralized the model setting in `voice_kiosk.py`, exposed it in startup logs/telemetry, and documented `.env` overrides; pytest: 55 passed.
- [x] T2 — Verified pinned `google-genai==3.9.0` has BLOCKING/NON_BLOCKING, response scheduling, resumption, context compression, both transcription fields, and realtime input config; no upgrade needed. The SDK enum is `INTERRUPT` (official page says `INTERRUPTED`), which is irrelevant for our blocking tools; docs also now recommend `gemini-live-1` for production while 3.8 remains stable/default. pytest: 55 passed.
- [x] T3 — Declared both tools BLOCKING, kept audio-only/transcription config, verified combined audio/transcript processing, and queued language/noise context notes until model-idle with `turn_complete=False`; pytest: 57 passed.
- [x] T4 — Revalidated that tool calls pause mic sends until the post-response turn completes, API errors reconnect using the resumption handle and visitor summary, and Gemini API errors retain the voice-service error mapping; no code change needed. pytest: 57 passed.
- [x] T5 — Confirmed transcript/turn-cutoff slip fallback, the origin-checked `/api/slip` button path, and same-visitor/service token deduplication within 30 seconds; existing focused and full pytest coverage passes (57 total).
- [x] T6 — Added isolated default/override model tests and multi-part audio/transcript coverage; blocking tools, idle-only notes, tool audio gating, APIError 1007 resumption/no-repeat greeting, ring-buffer flush, and one-slip fallback all pass. Full pytest: 59 passed.
- [x] T7 — Documented the active-model telemetry/startup indicator and updated the troubleshooting log/event checklist for the migrated Live context notes; pytest: 59 passed.
- [x] T8 — Final pytest: 59 passed; Uvicorn booted with the startup log showing `gemini-3.8-live`, and `GET /` returned HTTP 200. Pushed `use-gemini-3-8-live` to origin; real microphone/Gemini voice behavior still needs the manual test.

## Echo Guard and Turn-Taking
- [x] T1 — Added a 600 ms configurable playback tail, gates mic input during model receipt/buffer/device playback/tail, clears queued frames, and removed the replay ring; pytest: 60 passed.
- [x] T2 — Added a 3-second fuzzy token-overlap check before visitor detection/safety/UI broadcast; echo transcripts are logged and discarded, with focused match/drop tests. pytest: 62 passed.
- [x] T3 — Verified installed SDK fields/enums; defaults are LOW start/end sensitivity, 1000 ms silence, 300 ms prefix, with `NO_INTERRUPTION` plus the mic gate. Added `.env.example` overrides; pytest: 62 passed.
- [x] T4 — System instruction now greets once, asks at most one question, and waits silently; SDK `proactivity.proactive_audio=True` permits silence for irrelevant input. Official docs say proactive audio cannot be disabled (`false` errors), so the prompt and no-repeat reconnect context remain essential. pytest: 62 passed.
- [x] T5 — Added the static “Use headphones or a speaker far from the microphone.” tip directly below Start and a DOM-order test; pytest: 63 passed.
- [x] T6 — Fake-session tests verify mic discard through playback/tail, echo suppression before parsing/safety/UI, and a real post-tail English visitor still yields the correct name-change slip; corrected English name extraction for “and I want”. pytest: 64 passed.
- [x] T7 — Full pytest: 64 passed; Uvicorn booted with the active model in its startup log and `GET /` returned HTTP 200. README documents echo troubleshooting and tail/VAD settings; pushed `fix-echo-turn-taking` to origin.

## Mic Gate Recovery
- [x] T1 — Added timestamped per-second/transition gate logs, telemetry-backed Debug decision/reasons, and a visible state label; pytest: 71 passed.
- [x] T2 — Removed `model_busy` from mic gating, reopen after tool responses/playback tail, lowered tail default to 400 ms, and added a tested 4-second empty-buffer watchdog; pytest: 72 passed.
- [x] T3 — Kept fuzzy transcript suppression and added a recent-playback-RMS filter that drops low-level echo while allowing clear visitor speech; pytest: 73 passed.
- [x] T4 — Receive loop now tolerates messages without `server_content`, processes tool/session parts independently, and re-enters per-turn iterators; fake batches verified it; pytest: 74 passed.
- [x] T5 — Set `silence_duration_ms=700`/HIGH end sensitivity with 300 ms prefix padding, verified it reaches Live config, and added startup logging; pytest: 75 passed.
- [x] T6 — Fake Live tests cover no-turn-complete playback recovery, post-tail visitor audio/transcription and slip creation, tool-response gating, and watchdog reopening; full pytest: 76 passed.
- [x] T7 — Documented gate logs/state and VAD tuning; final pytest: 76 passed; Uvicorn booted on localhost with effective 700 ms VAD and `GET /` returned HTTP 200; committed and pushed `fix-mic-stays-closed`.
