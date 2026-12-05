import io
import os
import struct
import traceback
import wave
import av
import edge_tts
import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI()

# --- Settings ---
WAKE_WORDS = ["Nova ơi", "Nô va ơi", "Hey Nova", "Nova"]
MODELS_TO_TRY = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
APP_TOKEN = os.environ.get("APP_TOKEN", "")

# --- Default Voice Settings (paste your tuned /tune settings here to survive restarts) ---
VOICE_CONFIG = {
    "voice": "vi-VN-HoaiMyNeural",  # Or "vi-VN-NamMinhNeural" / "en-US-AriaNeural"
    "rate": 0,                      # -25 to +25 (%)
    "pitch": 0,                     # -15 to +15 (Hz)
    "hp_hz": 200,                   # High-pass bass cut (Hz) - stops small speaker rattle
    "clarity_db": 3.0,              # Vocal presence boost at 3 kHz (dB)
    "target_rms": 0.16,             # Average loudness
    "max_level": 0.38,              # Hard volume ceiling (lower if speaker clips)
    "drive": 0.0,                   # 0.0 = pure clean limiter (0% harmonic distortion)
}


class VoiceSettings(BaseModel):
    voice: str = "vi-VN-HoaiMyNeural"
    rate: int = 0
    pitch: int = 0
    hp_hz: float = 200.0
    clarity_db: float = 3.0
    target_rms: float = 0.16
    max_level: float = 0.38
    drive: float = 0.0
    test_text: str = "Xin chào! Đây là bài kiểm tra độ rõ của loa trên ESP32."


def check_token(request: Request) -> bool:
    if not APP_TOKEN:
        return True
    return request.headers.get("x-app-token") == APP_TOKEN


def pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wraps raw 16-bit mono PCM into an in-memory WAV file."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes[:usable])
    return buf.getvalue()


def clean_mic_pcm16k(raw_pcm: bytes) -> tuple[bytes, bool]:
    """Removes low rumble (<100Hz), rejects empty/rumble clips, and boosts quiet voices up to 8x."""
    usable = len(raw_pcm) - (len(raw_pcm) % 2)
    if usable < 6400:  # < 0.2 s at 16 kHz
        return b"", False

    samples = np.frombuffer(raw_pcm[:usable], dtype=np.int16).astype(np.float32) / 32768.0
    samples = samples - float(np.mean(samples))

    # 100 Hz high-pass removes fan hum, desk thumps, and motor rumble
    n = len(samples)
    freqs = np.fft.rfftfreq(n, d=1.0 / 16000.0)
    spec = np.fft.rfft(samples)
    hp_gain = 1.0 / np.sqrt(1.0 + (100.0 / np.maximum(freqs, 1e-3)) ** 4)
    hp_gain[0] = 0.0
    spec *= hp_gain
    samples = np.fft.irfft(spec, n=n).astype(np.float32)

    # Measure speech energy after removing rumble (drop quiet false triggers before calling Gemini)
    rms = float(np.sqrt(np.mean(samples ** 2))) + 1e-6
    peak_raw = float(np.max(np.abs(samples)))
    if rms < 0.008 and peak_raw < 0.04:
        return b"", False

    # Auto-gain (capped at 8x so silence isn't amplified into loud hiss) + clean peak guard
    gain = min(8.0, 0.12 / rms)
    samples = samples * gain
    peak = float(np.max(np.abs(samples))) + 1e-6
    if peak > 0.90:
        samples = samples * (0.90 / peak)

    cleaned = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    return cleaned.tobytes(), True


def process_pcm16k(raw_pcm: bytes, cfg: dict) -> bytes:
    """Applies studio-style EQ and clean limiting tuned for small 16kHz speakers."""
    samples = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if len(samples) == 0:
        return b""

    samples = samples - float(np.mean(samples))

    n = len(samples)
    freqs = np.fft.rfftfreq(n, d=1.0 / 16000.0)
    spec = np.fft.rfft(samples)

    hp_hz = float(cfg.get("hp_hz", 200.0))
    if hp_hz > 10.0:
        hp_gain = 1.0 / np.sqrt(1.0 + (hp_hz / np.maximum(freqs, 1e-3)) ** 4)
        hp_gain[0] = 0.0
        spec *= hp_gain

    clarity_db = float(cfg.get("clarity_db", 3.0))
    if abs(clarity_db) > 0.05:
        bell = np.exp(-0.5 * ((freqs - 3000.0) / 1100.0) ** 2)
        spec *= 10.0 ** ((clarity_db * bell) / 20.0)

    samples = np.fft.irfft(spec, n=n).astype(np.float32)

    rms = float(np.sqrt(np.mean(samples ** 2))) + 1e-6
    target_rms = float(cfg.get("target_rms", 0.16))
    samples = samples * (target_rms / rms)

    max_level = max(0.05, min(0.95, float(cfg.get("max_level", 0.38))))
    drive = float(cfg.get("drive", 0.0))
    if drive > 0.05:
        samples = np.tanh((samples / max_level) * drive) * max_level
    else:
        peak = float(np.max(np.abs(samples))) + 1e-6
        if peak > max_level:
            samples = samples * (max_level / peak)

    mono_i16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    return mono_i16.tobytes()


async def text_to_pcm16k_mono(text: str, cfg: dict | None = None) -> bytes:
    """Generates TTS audio with live settings and outputs 16kHz mono 16-bit PCM."""
    c = cfg or VOICE_CONFIG
    rate_str = f"{int(c.get('rate', 0)):+d}%"
    pitch_str = f"{int(c.get('pitch', 0)):+d}Hz"
    voice = c.get("voice", "vi-VN-HoaiMyNeural")

    communicate = edge_tts.Communicate(text, voice, rate=rate_str, pitch=pitch_str)
    mp3_bytes = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_bytes.extend(chunk["data"])

    pcm_out = bytearray()
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                pcm_out.extend(resampled.to_ndarray().tobytes())
        for resampled in resampler.resample(None):
            pcm_out.extend(resampled.to_ndarray().tobytes())

    return process_pcm16k(bytes(pcm_out), c)


async def pack_reply(reply_text: str, follow_up: bool = False) -> Response:
    reply_pcm = await text_to_pcm16k_mono(reply_text)
    text_bytes = reply_text.encode("utf-8")
    payload = struct.pack("<I", len(text_bytes)) + text_bytes + reply_pcm
    headers = {"X-Follow-Up": "1"} if follow_up else {}
    return Response(content=payload, media_type="application/octet-stream", headers=headers)


# --- Web Voice Tuner UI ---
TUNER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ESP32 Voice Clarity Tuner</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 16px; }
  .card { max-width: 560px; margin: 0 auto; background: #1e293b; border-radius: 14px; padding: 20px; box-shadow: 0 10px 30px rgba(0,0,0,.35); }
  h1 { font-size: 1.25rem; margin: 0 0 14px; color: #38bdf8; }
  label { display: flex; justify-content: space-between; font-size: .9rem; margin-top: 12px; color: #cbd5e1; }
  .val { color: #38bdf8; font-weight: 600; }
  input[type=range], select, input[type=text], input[type=password], textarea {
    width: 100%; box-sizing: border-box; margin-top: 4px;
    background: #0f172a; color: #f8fafc; border: 1px solid #334155; border-radius: 8px; padding: 8px 10px;
  }
  input[type=range] { padding: 0; accent-color: #38bdf8; }
  .presets { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 12px 0; }
  button {
    cursor: pointer; border: none; border-radius: 8px; padding: 10px 12px;
    font-weight: 600; font-size: .9rem; background: #334155; color: #f8fafc;
  }
  button:hover { background: #475569; }
  .primary { background: #0284c7; width: 100%; margin-top: 14px; padding: 12px; font-size: 1rem; }
  .primary:hover { background: #0369a1; }
  .row { display: flex; gap: 8px; margin-top: 10px; }
  audio { width: 100%; margin-top: 14px; }
  .status { margin-top: 10px; font-size: .85rem; color: #94a3b8; min-height: 1.2em; }
  pre { background: #020617; padding: 10px; border-radius: 8px; font-size: .78rem; overflow-x: auto; color: #7dd3fc; margin-top: 12px; }
</style>
</head>
<body>
<div class="card">
  <h1>ESP32 Voice Clarity Tuner</h1>

  <label>APP_TOKEN (same as Render secret)</label>
  <input id="token" type="password" placeholder="Enter your APP_TOKEN" />

  <div class="presets">
    <button onclick="applyPreset('vi')">Vietnamese Clear</button>
    <button onclick="applyPreset('tiny')">Tiny Speaker Anti-Rattle</button>
    <button onclick="applyPreset('clear')">English Crystal Clear</button>
    <button onclick="applyPreset('loud')">Louder &amp; Punchy</button>
  </div>

  <label>TTS Voice</label>
  <select id="voice">
    <option value="vi-VN-HoaiMyNeural">vi-VN-HoaiMyNeural (Vietnamese Female)</option>
    <option value="vi-VN-NamMinhNeural">vi-VN-NamMinhNeural (Vietnamese Male)</option>
    <option value="en-US-AriaNeural">en-US-AriaNeural (English Female, Crisp)</option>
    <option value="en-US-JennyNeural">en-US-JennyNeural (English Female, Natural)</option>
    <option value="en-US-AndrewNeural">en-US-AndrewNeural (English Male, Clear)</option>
    <option value="en-US-GuyNeural">en-US-GuyNeural (English Male, Warm)</option>
    <option value="en-GB-SoniaNeural">en-GB-SoniaNeural (UK Female)</option>
  </select>

  <label>Speech Speed <span class="val" id="v_rate">0%</span></label>
  <input id="rate" type="range" min="-25" max="25" step="1" value="0" />

  <label>Pitch <span class="val" id="v_pitch">0 Hz</span></label>
  <input id="pitch" type="range" min="-15" max="15" step="1" value="0" />

  <label>Bass Cut (High-Pass) <span class="val" id="v_hp_hz">200 Hz</span></label>
  <input id="hp_hz" type="range" min="0" max="400" step="10" value="200" />

  <label>Vocal Clarity Boost (3 kHz) <span class="val" id="v_clarity_db">+3.0 dB</span></label>
  <input id="clarity_db" type="range" min="-2" max="6" step="0.5" value="3.0" />

  <label>Average Loudness (RMS) <span class="val" id="v_target_rms">0.16</span></label>
  <input id="target_rms" type="range" min="0.06" max="0.30" step="0.01" value="0.16" />

  <label>Volume Ceiling (Max Level) <span class="val" id="v_max_level">0.38</span></label>
  <input id="max_level" type="range" min="0.10" max="0.85" step="0.02" value="0.38" />

  <label>Soft Saturation Drive (0 = Pure Clean) <span class="val" id="v_drive">0.0</span></label>
  <input id="drive" type="range" min="0" max="1.6" step="0.1" value="0" />

  <label>Test Sentence</label>
  <textarea id="test_text" rows="2">Xin chào! Đây là bài kiểm tra độ rõ của loa trên ESP32.</textarea>

  <button class="primary" onclick="saveAndPreview()">Apply Live to ESP32 &amp; Preview Here</button>
  <audio id="player" controls></audio>
  <div class="status" id="status">Ready. Changes apply immediately to your ESP32.</div>

  <div class="row">
    <button style="flex:1" onclick="copyPython()">Copy Python Defaults for app.py</button>
  </div>
  <pre id="pyOut"></pre>
</div>

<script>
const FIELDS = ["rate", "pitch", "hp_hz", "clarity_db", "target_rms", "max_level", "drive"];
const PRESETS = {
  vi:    { voice: "vi-VN-HoaiMyNeural", rate: 0, pitch: 0, hp_hz: 200, clarity_db: 3.0, target_rms: 0.16, max_level: 0.38, drive: 0.0,
           test_text: "Xin chào! Đây là bài kiểm tra độ rõ của loa trên ESP32." },
  tiny:  { voice: "vi-VN-HoaiMyNeural", rate: -5, pitch: 4, hp_hz: 280, clarity_db: 4.5, target_rms: 0.14, max_level: 0.30, drive: 0.0,
           test_text: "Xin chào! Loa nhỏ nghe rất rõ và không bị rè." },
  clear: { voice: "en-US-AriaNeural", rate: 0, pitch: 0, hp_hz: 200, clarity_db: 3.0, target_rms: 0.16, max_level: 0.38, drive: 0.0,
           test_text: "Hello! Testing my voice clarity on the speaker. One, two, three." },
  loud:  { voice: "vi-VN-NamMinhNeural", rate: 0, pitch: 0, hp_hz: 220, clarity_db: 3.5, target_rms: 0.22, max_level: 0.48, drive: 0.9,
           test_text: "Xin chào! Giọng nói rõ ràng và âm lượng lớn hơn." }
};

function getPayload() {
  return {
    voice: document.getElementById("voice").value,
    rate: parseInt(document.getElementById("rate").value, 10),
    pitch: parseInt(document.getElementById("pitch").value, 10),
    hp_hz: parseFloat(document.getElementById("hp_hz").value),
    clarity_db: parseFloat(document.getElementById("clarity_db").value),
    target_rms: parseFloat(document.getElementById("target_rms").value),
    max_level: parseFloat(document.getElementById("max_level").value),
    drive: parseFloat(document.getElementById("drive").value),
    test_text: document.getElementById("test_text").value.trim() || "Xin chào!"
  };
}

function updateLabels() {
  const p = getPayload();
  document.getElementById("v_rate").textContent = (p.rate >= 0 ? "+" : "") + p.rate + "%";
  document.getElementById("v_pitch").textContent = (p.pitch >= 0 ? "+" : "") + p.pitch + " Hz";
  document.getElementById("v_hp_hz").textContent = p.hp_hz + " Hz";
  document.getElementById("v_clarity_db").textContent = (p.clarity_db >= 0 ? "+" : "") + p.clarity_db.toFixed(1) + " dB";
  document.getElementById("v_target_rms").textContent = p.target_rms.toFixed(2);
  document.getElementById("v_max_level").textContent = p.max_level.toFixed(2);
  document.getElementById("v_drive").textContent = p.drive === 0 ? "0.0 (Clean)" : p.drive.toFixed(1);

  const cfg = { ...p };
  delete cfg.test_text;
  document.getElementById("pyOut").textContent = "VOICE_CONFIG = " + JSON.stringify(cfg, null, 4);
}

function applyPreset(name) {
  const p = PRESETS[name];
  for (const [k, v] of Object.entries(p)) {
    const el = document.getElementById(k);
    if (el) el.value = v;
  }
  updateLabels();
}

async function saveAndPreview() {
  const status = document.getElementById("status");
  const token = document.getElementById("token").value.trim();
  localStorage.setItem("esp32_app_token", token);
  status.textContent = "Applying to ESP32 & generating 16 kHz preview...";

  try {
    const res = await fetch("/api/voice/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-App-Token": token },
      body: JSON.stringify(getPayload())
    });
    if (!res.ok) {
      status.textContent = "Error " + res.status + ": " + (await res.text());
      return;
    }
    const blob = await res.blob();
    const player = document.getElementById("player");
    player.src = URL.createObjectURL(blob);
    await player.play();
    status.textContent = "Saved live! Now tap or hold BOOT on your ESP32 to hear these settings.";
  } catch (err) {
    status.textContent = "Request failed: " + err;
  }
}

function copyPython() {
  navigator.clipboard.writeText(document.getElementById("pyOut").textContent);
  document.getElementById("status").textContent = "Copied VOICE_CONFIG! Paste into app.py to make permanent.";
}

async function init() {
  document.getElementById("token").value = localStorage.getItem("esp32_app_token") || "";
  FIELDS.forEach(id => document.getElementById(id).addEventListener("input", updateLabels));
  document.getElementById("voice").addEventListener("change", updateLabels);
  try {
    const res = await fetch("/api/voice");
    if (res.ok) {
      const cfg = await res.json();
      for (const [k, v] of Object.entries(cfg)) {
        const el = document.getElementById(k);
        if (el) el.value = v;
      }
    }
  } catch {}
  updateLabels();
}
init();
</script>
</body>
</html>
"""


@app.get("/")
async def health():
    return {"status": "ok", "wake_words": WAKE_WORDS, "tuner": "/tune"}


@app.get("/tune", response_class=HTMLResponse)
async def voice_tuner_page():
    return HTMLResponse(content=TUNER_HTML)


@app.get("/api/voice")
async def get_voice_config():
    return JSONResponse(content=VOICE_CONFIG)


@app.post("/api/voice/preview")
async def update_and_preview_voice(settings: VoiceSettings, request: Request):
    if not check_token(request):
        return Response(content="Invalid APP_TOKEN", status_code=401)

    VOICE_CONFIG.update(settings.model_dump(exclude={"test_text"}))
    pcm = await text_to_pcm16k_mono(settings.test_text, VOICE_CONFIG)
    wav_bytes = pcm16_to_wav(pcm, sample_rate=16000)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.get("/greeting")
async def greeting_endpoint(request: Request):
    if not check_token(request):
        return Response(content="Unauthorized", status_code=401)

    cfg = dict(VOICE_CONFIG)
    if not str(cfg.get("voice", "")).startswith("vi-VN"):
        cfg["voice"] = "vi-VN-HoaiMyNeural"

    reply_text = "Xin chào!"
    reply_pcm = await text_to_pcm16k_mono(reply_text, cfg)
    text_bytes = reply_text.encode("utf-8")
    payload = struct.pack("<I", len(text_bytes)) + text_bytes + reply_pcm
    return Response(content=payload, media_type="application/octet-stream")


@app.post("/chat")
async def chat_endpoint(request: Request):
    try:
        if not check_token(request):
            return Response(content="Unauthorized", status_code=401)

        raw_pcm = await request.body()
        cleaned_pcm, has_speech = clean_mic_pcm16k(raw_pcm)
        if not has_speech:
            print("Dropped empty/rumble clip before Gemini")
            return Response(content=b"\x00\x00\x00\x00", media_type="application/octet-stream")

        wav_bytes = pcm16_to_wav(cleaned_pcm, sample_rate=16000)
        skip_wake = request.headers.get("x-skip-wakeword") == "1"

        if skip_wake:
            prompt = (
                "Listen to the audio clip (Vietnamese or English).\n"
                "1. If it is only silence, background noise, or unintelligible, reply with ONLY: IGNORE\n"
                "2. Otherwise, reply naturally in the same language (prefer Vietnamese if spoken in Vietnamese) "
                "in 1-2 short conversational sentences (max 150 chars, plain text, no markdown or emojis)."
            )
        else:
            prompt = (
                f"Listen to the audio clip (Vietnamese or English). The wake words are: {', '.join(WAKE_WORDS)} "
                "(accept phonetically close pronunciations like 'No va oi', 'Lova oi', 'Hey No va').\n"
                "1. If the speaker does NOT say a wake word (or it is just noise), reply with ONLY: IGNORE\n"
                "2. If the speaker ONLY says the wake word with no question or request, reply with ONLY: WAKE_ONLY\n"
                "3. Otherwise, ignore the wake word and answer their request naturally in the same language "
                "in 1-2 short conversational sentences (max 150 chars, plain text, no markdown or emojis)."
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
            return await pack_reply("Mình nghe đây!", follow_up=True)

        return await pack_reply(reply_text, follow_up=False)

    except Exception as e:
        traceback.print_exc()
        return Response(content=str(e), status_code=500)
