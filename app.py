import io
import os
import struct
import traceback
import wave
import av
import edge_tts
import numpy as np
from fastapi import FastAPI, Request, Response
from google import genai
from google.genai import types

app = FastAPI()

# --- Settings ---
WAKE_WORDS = ["Hey Nova", "Nova", "Hey Gemini"]
TTS_VOICE = "en-US-AriaNeural"  # For Vietnamese: "vi-VN-HoaiMyNeural"
MODELS_TO_TRY = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]

# Set GEMINI_API_KEY (and optional APP_TOKEN) in your cloud host's Secrets
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
APP_TOKEN = os.environ.get("APP_TOKEN", "")


def pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wraps raw 16-bit mono PCM into an in-memory WAV file for Gemini."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes[:usable])
    return buf.getvalue()


async def text_to_pcm24k(text: str, max_level: float = 0.65) -> bytes:
    """Generates TTS audio and outputs 24kHz stereo 16-bit PCM for MAX98357A."""
    communicate = edge_tts.Communicate(text, TTS_VOICE)
    mp3_bytes = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_bytes.extend(chunk["data"])

    pcm_out = bytearray()
    resampler = av.AudioResampler(format="s16", layout="mono", rate=24000)
    with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                pcm_out.extend(resampled.to_ndarray().tobytes())
        for resampled in resampler.resample(None):
            pcm_out.extend(resampled.to_ndarray().tobytes())

    samples = np.frombuffer(pcm_out, dtype=np.int16).astype(np.float32) / 32768.0
    if len(samples) > 64:
        low = np.convolve(samples, np.ones(64, dtype=np.float32) / 64.0, mode="same")
        samples = samples - low

    rms = np.sqrt(np.mean(samples ** 2)) + 1e-6
    samples = samples * (0.22 / rms)
    samples = np.tanh(samples * 1.2) * max_level

    mono_i16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    stereo_i16 = np.repeat(mono_i16, 2)
    return stereo_i16.tobytes()


async def pack_reply(reply_text: str, follow_up: bool = False) -> Response:
    reply_pcm = await text_to_pcm24k(reply_text)
    text_bytes = reply_text.encode("utf-8")
    payload = struct.pack("<I", len(text_bytes)) + text_bytes + reply_pcm
    headers = {"X-Follow-Up": "1"} if follow_up else {}
    return Response(content=payload, media_type="application/octet-stream", headers=headers)


@app.get("/")
async def health():
    return {"status": "ok", "wake_words": WAKE_WORDS}


@app.post("/chat")
async def chat_endpoint(request: Request):
    try:
        # Optional simple auth check so strangers can't use your API key
        if APP_TOKEN and request.headers.get("x-app-token") != APP_TOKEN:
            return Response(content="Unauthorized", status_code=401)

        raw_pcm = await request.body()
        if len(raw_pcm) < 6400:  # Ignore clicks/blips (< 0.2s at 16 kHz)
            return Response(content=b"\x00\x00\x00\x00", media_type="application/octet-stream")

        wav_bytes = pcm16_to_wav(raw_pcm, sample_rate=16000)
        skip_wake = request.headers.get("x-skip-wakeword") == "1"

        if skip_wake:
            prompt = (
                "Listen to the audio clip.\n"
                "1. If it is only silence, background noise, or unintelligible, reply with ONLY: IGNORE\n"
                "2. Otherwise, answer the speaker in 1-2 short, conversational sentences "
                "(max 150 chars, plain text, no markdown or emojis)."
            )
        else:
            prompt = (
                f"Listen to the audio clip. The wake words are: {', '.join(WAKE_WORDS)}.\n"
                "1. If the speaker does NOT say one of the wake words (or it is just noise), reply with ONLY: IGNORE\n"
                "2. If the speaker ONLY says the wake word with no question or request, reply with ONLY: WAKE_ONLY\n"
                "3. Otherwise, ignore the wake word and answer their request in 1-2 short, conversational sentences "
                "(max 150 chars, plain text, no markdown or emojis)."
            )

        audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")

        reply_text = None
        last_err = None
        for model_name in MODELS_TO_TRY:
            try:
                ai_res = client.models.generate_content(
                    model=model_name,
                    contents=[prompt, audio_part],
                )
                reply_text = (ai_res.text or "").strip().replace("\n", " ")
                print(f"AI ({model_name}): {reply_text}")
                break
            except Exception as err:
                print(f"Model {model_name} failed: {err}")
                last_err = err

        if not reply_text:
            raise last_err

        tag = reply_text.strip(" .!\"'").upper()
        if tag == "IGNORE":
            return Response(content=b"\x00\x00\x00\x00", media_type="application/octet-stream")

        if tag == "WAKE_ONLY":
            return await pack_reply("Yes, I'm listening!", follow_up=True)

        return await pack_reply(reply_text, follow_up=False)

    except Exception as e:
        traceback.print_exc()
        return Response(content=str(e), status_code=500)