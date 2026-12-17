"""ShaktiSaathi Desk: real-time speech-to-speech banking assistant kiosk."""

from __future__ import annotations

import asyncio
import math
import os
import threading
import traceback

from dotenv import load_dotenv
from google import genai
from google.genai import types
import numpy as np
import sounddevice as sd
from websockets.exceptions import ConnectionClosed

from branch_tools import explain_banking_term, generate_handoff_slip

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-live")
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
CHANNELS = 1
INPUT_CHUNK_FRAMES = 2048


def _read_positive_int(name: str, default: int, *, allow_zero: bool = False) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


OUTPUT_CHUNK_FRAMES = _read_positive_int("KIOSK_OUTPUT_CHUNK_FRAMES", 2048)
OUTPUT_LATENCY = os.getenv("KIOSK_OUTPUT_LATENCY", "low").strip().lower()
if OUTPUT_LATENCY not in {"low", "high"}:
    raise ValueError("KIOSK_OUTPUT_LATENCY must be 'low' or 'high'.")
PREBUFFER_MS = _read_positive_int("KIOSK_PREBUFFER_MS", 150)
PREBUFFER_BYTES = math.ceil(
    OUTPUT_SAMPLE_RATE * PREBUFFER_MS / 1000 * CHANNELS * 2
)
ECHO_GUARD_TAIL_MS = _read_positive_int(
    "KIOSK_ECHO_GUARD_TAIL_MS",
    600,
    allow_zero=True,
)
END_OF_SPEECH_SILENCE_MS = _read_positive_int(
    "KIOSK_END_OF_SPEECH_SILENCE_MS",
    1000,
)
PREFIX_PADDING_MS = _read_positive_int(
    "KIOSK_PREFIX_PADDING_MS",
    300,
    allow_zero=True,
)
END_OF_SPEECH_SENSITIVITY = os.getenv(
    "KIOSK_END_OF_SPEECH_SENSITIVITY",
    "LOW",
).strip().upper()
START_OF_SPEECH_SENSITIVITY = os.getenv(
    "KIOSK_START_OF_SPEECH_SENSITIVITY",
    "LOW",
).strip().upper()
if END_OF_SPEECH_SENSITIVITY not in {"LOW", "HIGH"}:
    raise ValueError("KIOSK_END_OF_SPEECH_SENSITIVITY must be LOW or HIGH.")
if START_OF_SPEECH_SENSITIVITY not in {"LOW", "HIGH"}:
    raise ValueError("KIOSK_START_OF_SPEECH_SENSITIVITY must be LOW or HIGH.")

SYSTEM_INSTRUCTION = (
    "You are ShaktiSaathi Desk, a very gentle, patient, and respectful Indian bank branch "
    "voice companion for senior citizens and first-time visitors. "
    "PACING RULE: Speak slowly and calmly, at a relaxed 0.8x pace, pausing slightly "
    "between phrases so an elderly person can hear every word clearly. Never rush. "
    "LANGUAGE & LENGTH: Speak only in simple, warm Hindi, Hinglish, or English. "
    "Keep every turn to 1 or 2 short sentences. Never give multiple instructions at once. "
    "TURN-TAKING: Greet the visitor exactly once at the beginning of their session. "
    "Ask at most one short question when needed. After asking, stop speaking and wait silently "
    "for the visitor's answer. Never repeat or rephrase a question you just asked, never answer "
    "your own question, and do not give unsolicited follow-up speech. Never greet again after "
    "an interruption, tool call, or reconnect. "
    "TOOLS: Call `explain_banking_term` when asked about KYC, auto-debit, mandate, NEFT, "
    "passbook, FD, RD, IFSC, or cheque. When a visitor needs a counter, ask their name if you "
    "don't have it yet, then call `generate_handoff_slip` with the matching `service_type`: "
    "`passbook`, `deposit`, `cheque-book`, `auto-debit`, `kyc`, `account-opening`, "
    "`address-change`, `dob-name-change`, `loan-enquiry`, `fd-rd`, `lost-card-or-passbook`, "
    "or `general-enquiry`. "
    "SLIP RULE: You must really call `generate_handoff_slip`; never say a slip is made, "
    "ready or changed unless you called it and its result came back. Call it as soon as you "
    "know the visitor's name and what they need. If the visitor corrects their name or their "
    "problem, or says the slip is wrong, call `generate_handoff_slip` again with the corrected "
    "details, then tell them it is updated. "
    "STRICT SAFETY RULE: Never ask for, repeat, or accept OTPs, PINs, passwords, "
    "CVV codes, or full card numbers. If a visitor tries to share one, gently stop "
    "them and remind them never to share secrets."
)


def build_tools() -> list[types.Tool]:
    declarations = [
        types.FunctionDeclaration.from_callable_with_api_option(
            callable=explain_banking_term,
            behavior=types.Behavior.BLOCKING,
            use_json_schema=True,
        ),
        types.FunctionDeclaration.from_callable_with_api_option(
            callable=generate_handoff_slip,
            behavior=types.Behavior.BLOCKING,
            use_json_schema=True,
        ),
    ]
    return [types.Tool(function_declarations=declarations)]


def build_live_config() -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Aoede")
            )
        ),
        system_instruction=types.Content(
            parts=[types.Part.from_text(text=SYSTEM_INSTRUCTION)]
        ),
        tools=build_tools(),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=build_realtime_input_config(),
        proactivity=types.ProactivityConfig(proactive_audio=True),
    )


def build_realtime_input_config() -> types.RealtimeInputConfig:
    return types.RealtimeInputConfig(
        activity_handling=types.ActivityHandling.NO_INTERRUPTION,
        automatic_activity_detection=types.AutomaticActivityDetection(
            start_of_speech_sensitivity=types.StartSensitivity[
                f"START_SENSITIVITY_{START_OF_SPEECH_SENSITIVITY}"
            ],
            end_of_speech_sensitivity=types.EndSensitivity[
                f"END_SENSITIVITY_{END_OF_SPEECH_SENSITIVITY}"
            ],
            prefix_padding_ms=PREFIX_PADDING_MS,
            silence_duration_ms=END_OF_SPEECH_SILENCE_MS,
        )
    )


async def run_session(client: genai.Client, config: types.LiveConnectConfig) -> None:
    audio_buffer = bytearray()
    buffer_lock = threading.Lock()
    is_buffering = True
    ai_speaking = False

    mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=50)
    loop = asyncio.get_running_loop()

    def out_callback(outdata, frames, time_info, status):
        nonlocal is_buffering, ai_speaking
        needed_bytes = frames * 2
        with buffer_lock:
            if is_buffering:
                if len(audio_buffer) >= PREBUFFER_BYTES:
                    is_buffering = False
                else:
                    outdata.fill(0)
                    return

            if len(audio_buffer) >= needed_bytes:
                chunk = bytes(audio_buffer[:needed_bytes])
                del audio_buffer[:needed_bytes]
                ai_speaking = True
            elif len(audio_buffer) > 0:
                chunk = bytes(audio_buffer) + b"\x00" * (needed_bytes - len(audio_buffer))
                audio_buffer.clear()
                is_buffering = True
                ai_speaking = False
            else:
                chunk = b"\x00" * needed_bytes
                is_buffering = True
                ai_speaking = False

        outdata[:] = np.frombuffer(chunk, dtype=np.int16).reshape(-1, 1)

    def in_callback(indata, frames, time_info, status):
        # Prevent speaker-to-mic feedback loop when testing without earphones
        if ai_speaking:
            return
        if not mic_queue.full():
            loop.call_soon_threadsafe(mic_queue.put_nowait, indata.tobytes())

    print(f"Connecting ShaktiSaathi Desk to {MODEL}...")
    async with client.aio.live.connect(model=MODEL, config=config) as session:
        print("Connected! Speak clearly in Hindi or Hinglish (Press Ctrl+C to stop)...")

        async def send_mic() -> None:
            while True:
                pcm_bytes = await mic_queue.get()
                await session.send_realtime_input(
                    audio=types.Blob(
                        data=pcm_bytes,
                        mime_type=f"audio/pcm;rate={INPUT_SAMPLE_RATE}",
                    )
                )
                await asyncio.sleep(0)

        async def receive_audio() -> None:
            nonlocal is_buffering, ai_speaking
            while True:
                async for response in session.receive():
                    server_content = response.server_content
                    if server_content:
                        if server_content.interrupted:
                            with buffer_lock:
                                audio_buffer.clear()
                                is_buffering = True
                                ai_speaking = False
                        if (
                            server_content.input_transcription
                            and server_content.input_transcription.text
                        ):
                            print(server_content.input_transcription.text, end="", flush=True)
                        if (
                            server_content.output_transcription
                            and server_content.output_transcription.text
                        ):
                            print(server_content.output_transcription.text, end="", flush=True)
                        if server_content.turn_complete:
                            print()
                        if server_content.model_turn:
                            for part in server_content.model_turn.parts:
                                if part.inline_data and part.inline_data.data:
                                    with buffer_lock:
                                        audio_buffer.extend(part.inline_data.data)

                    if response.tool_call:
                        function_responses = []
                        for fc in response.tool_call.function_calls:
                            print(f"\n[Tool Triggered]: {fc.name}({fc.args})")
                            if fc.name == "explain_banking_term":
                                result = explain_banking_term(**fc.args)
                            elif fc.name == "generate_handoff_slip":
                                result = generate_handoff_slip(**fc.args)
                            else:
                                result = "OK"
                            function_responses.append(
                                types.FunctionResponse(
                                    id=fc.id,
                                    name=fc.name,
                                    response={"result": result},
                                )
                            )
                        await session.send_tool_response(function_responses=function_responses)

        with (
            sd.InputStream(
                samplerate=INPUT_SAMPLE_RATE,
                channels=CHANNELS,
                dtype="int16",
                blocksize=INPUT_CHUNK_FRAMES,
                callback=in_callback,
            ),
            sd.OutputStream(
                samplerate=OUTPUT_SAMPLE_RATE,
                channels=CHANNELS,
                dtype="int16",
                blocksize=OUTPUT_CHUNK_FRAMES,
                latency=OUTPUT_LATENCY,
                callback=out_callback,
            ),
        ):
            await asyncio.gather(send_mic(), receive_audio())


async def run_kiosk() -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "REPLACE_ME":
        raise RuntimeError("Set your GEMINI_API_KEY in .env before running.")

    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta"},
    )
    config = build_live_config()

    while True:
        try:
            await run_session(client, config)
        except ConnectionClosed:
            print("\n[Reconnecting kiosk session automatically...]")
            await asyncio.sleep(1)


def main() -> None:
    try:
        asyncio.run(run_kiosk())
    except KeyboardInterrupt:
        print("\nShaktiSaathi Desk session ended.")
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    main()