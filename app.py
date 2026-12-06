from collections import deque
from datetime import datetime, timedelta, timezone
import io
import os
import re
import random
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
VALID_EMOTIONS = {"happy", "sad", "angry", "surprised", "love", "confused", "sleepy", "neutral"}
VN_TZ = timezone(timedelta(hours=7))

INTRO_TEXT = (
    "Xin chào! Mình là Nova, robot trợ lý AI của bạn. "
    "Mình đã kết nối mạng thành công rồi! "
    "Hôm nay của bạn thế nào, có chuyện gì vui muốn kể cho mình nghe không?"
)

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
APP_TOKEN = os.environ.get("APP_TOKEN", "")

# --- In-Memory Logs & Short-Term Conversation Memory ---
HEARING_HISTORY = deque(maxlen=15)
CHAT_HISTORY = deque(maxlen=6)  # Keeps last 6 exchanges so follow-up Q&A stays in context
IDLE_TALK_HISTORY = deque(maxlen=6)
FALLBACK_IDLE_PROMPTS = [
    ("love", "Bạn có biết các bạn nhỏ tự kỷ ở trường rất cần sự kiên nhẫn và lắng nghe không? Bạn đã từng chơi cùng bạn ấy chưa?"),
    ("happy", "Khi trò chuyện với bạn nhỏ tự kỷ ở lớp, nói chậm rãi và rõ ràng giúp bạn ấy thấy an toàn hơn đấy. Bạn thấy điều này có dễ làm không?"),
    ("neutral", "Tiếng ồn lớn ở trường đôi khi làm các bạn tự kỷ bị quá tải. Theo bạn, lớp học nên làm gì để các bạn ấy thấy thoải mái hơn?"),
]
NEXT_EVENT_ID = 1

# --- Default Voice Settings (paste your tuned /tune settings here to survive restarts) ---
VOICE_CONFIG = {
    "voice": "vi-VN-HoaiMyNeural",  # Or "vi-VN-NamMinhNeural" / "en-US-AriaNeural"
    "rate": 0,                      # -25 to +25 (%)
    "pitch": 0,                     # -15 to +15 (Hz)
    "hp_hz": 200,                   # High-pass bass cut (Hz)
    "clarity_db": 3.0,              # Vocal presence boost at 3 kHz (dB)
    "target_rms": 0.16,             # Average loudness
    "max_level": 0.38,              # Hard volume ceiling
    "drive": 0.0,                   # 0.0 = pure clean limiter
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


def check_token(request: Request, allow_query: bool = False) -> bool:
    if not APP_TOKEN:
        return True
    if request.headers.get("x-app-token") == APP_TOKEN:
        return True
    if allow_query and request.query_params.get("token") == APP_TOKEN:
        return True
    return False


def format_chat_history() -> str:
    if not CHAT_HISTORY:
        return ""
    lines = ["Recent conversation context (use this to understand answers to your previous question):"]
    for user_said, nova_said in CHAT_HISTORY:
        lines.append(f"- User: {user_said}")
        lines.append(f"- Nova: {nova_said}")
    return "\n".join(lines) + "\n\n"


def log_hearing_event(
    mode: str,
    status: str,
    heard: str,
    emotion: str,
    reply: str,
    stats: dict,
    raw_wav: bytes,
    clean_wav: bytes,
):
    global NEXT_EVENT_ID
    event = {
        "id": NEXT_EVENT_ID,
        "time": datetime.now(VN_TZ).strftime("%H:%M:%S"),
        "mode": mode,
        "status": status,
        "heard": heard,
        "emotion": emotion,
        "reply": reply,
        "duration_s": round(stats.get("duration_s", 0.0), 2),
        "rms": round(stats.get("rms", 0.0), 4),
        "peak": round(stats.get("peak", 0.0), 3),
        "has_raw": len(raw_wav) > 44,
        "has_clean": len(clean_wav) > 44,
        "raw_wav": raw_wav,
        "clean_wav": clean_wav,
    }
    NEXT_EVENT_ID += 1
    HEARING_HISTORY.appendleft(event)


def parse_tags_and_text(raw_text: str) -> tuple[str, bool, str]:
    """Extracts leading [EMOTION] and optional [END] tags."""
    emotion = "neutral"
    end_chat = False
    text = raw_text.strip()

    while True:
        m = re.match(r"^\s*\[([A-Za-z_]+)\]\s*(.*)$", text, flags=re.DOTALL)
        if not m:
            break
        tag = m.group(1).lower()
        rest = m.group(2).strip()
        if tag in VALID_EMOTIONS:
            emotion = tag
            text = rest
        elif tag in ("end", "bye", "end_chat"):
            end_chat = True
            text = rest
        else:
            break

    return emotion, end_chat, text


def parse_heard_and_reply(raw_text: str) -> tuple[str, str]:
    """Parses Gemini's 2-line HEARD / REPLY output."""
    heard = ""
    reply = ""
    for line in raw_text.splitlines():
        clean_line = line.strip().lstrip("*- ").strip()
        clean_line = re.sub(r"^\*\*(HEARD|REPLY)\*\*\s*:", r"\1:", clean_line, flags=re.IGNORECASE)
        if re.match(r"^HEARD\s*:", clean_line, flags=re.IGNORECASE):
            heard = re.sub(r"^HEARD\s*:\s*", "", clean_line, flags=re.IGNORECASE).strip()
        elif re.match(r"^REPLY\s*:", clean_line, flags=re.IGNORECASE):
            reply = re.sub(r"^REPLY\s*:\s*", "", clean_line, flags=re.IGNORECASE).strip()

    if not reply:
        reply = raw_text.strip().replace("\n", " ")
    if not heard:
        heard = "(không có bản chép lời)"
    return heard, reply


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


def clean_mic_pcm16k(raw_pcm: bytes) -> tuple[bytes, bool, dict]:
    """Removes low rumble (<100Hz), rejects empty/rumble clips, and boosts quiet voices up to 8x."""
    usable = len(raw_pcm) - (len(raw_pcm) % 2)
    duration_s = usable / 32000.0
    if usable < 6400:  # < 0.2 s at 16 kHz
        return b"", False, {"duration_s": duration_s, "rms": 0.0, "peak": 0.0}

    samples = np.frombuffer(raw_pcm[:usable], dtype=np.int16).astype(np.float32) / 32768.0
    samples = samples - float(np.mean(samples))

    n = len(samples)
    freqs = np.fft.rfftfreq(n, d=1.0 / 16000.0)
    spec = np.fft.rfft(samples)
    hp_gain = 1.0 / np.sqrt(1.0 + (100.0 / np.maximum(freqs, 1e-3)) ** 4)
    hp_gain[0] = 0.0
    spec *= hp_gain
    samples = np.fft.irfft(spec, n=n).astype(np.float32)

    rms = float(np.sqrt(np.mean(samples ** 2))) + 1e-6
    peak_raw = float(np.max(np.abs(samples)))
    stats = {"duration_s": duration_s, "rms": rms, "peak": peak_raw}

    if rms < 0.008 and peak_raw < 0.04:
        return b"", False, stats

    gain = min(8.0, 0.12 / rms)
    samples = samples * gain
    peak = float(np.max(np.abs(samples))) + 1e-6
    if peak > 0.90:
        samples = samples * (0.90 / peak)

    cleaned = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    return cleaned.tobytes(), True, stats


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
    """Generates TTS audio with retry on transient Edge-TTS drops and outputs 16kHz mono PCM."""
    c = cfg or VOICE_CONFIG
    rate_str = f"{int(c.get('rate', 0)):+d}%"
    pitch_str = f"{int(c.get('pitch', 0)):+d}Hz"
    voice = c.get("voice", "vi-VN-HoaiMyNeural")

    mp3_bytes = bytearray()
    last_err = None
    for attempt in range(2):
        try:
            mp3_bytes.clear()
            communicate = edge_tts.Communicate(text, voice, rate=rate_str, pitch=pitch_str)
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    mp3_bytes.extend(chunk["data"])
            if len(mp3_bytes) > 0:
                break
            last_err = RuntimeError("Empty audio from edge-tts")
        except Exception as err:
            last_err = err
            print(f"edge-tts attempt {attempt + 1} failed: {err}")
        await asyncio.sleep(0.4)

    if len(mp3_bytes) == 0:
        raise last_err

    pcm_out = bytearray()
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                pcm_out.extend(resampled.to_ndarray().tobytes())
        for resampled in resampler.resample(None):
            pcm_out.extend(resampled.to_ndarray().tobytes())

    return process_pcm16k(bytes(pcm_out), c)


async def pack_reply(
    reply_text: str,
    follow_up: bool = False,
    emotion: str = "neutral",
    unclear: bool = False,
    cfg: dict | None = None,
) -> Response:
    emo = emotion if emotion in VALID_EMOTIONS else "neutral"
    reply_pcm = await text_to_pcm16k_mono(reply_text, cfg)
    text_bytes = reply_text.encode("utf-8")
    payload = struct.pack("<I", len(text_bytes)) + text_bytes + reply_pcm
    headers = {"X-Emotion": emo}
    if follow_up:
        headers["X-Follow-Up"] = "1"
    if unclear:
        headers["X-Unclear"] = "1"
    return Response(content=payload, media_type="application/octet-stream", headers=headers)


# --- Live Hearing Monitor UI (/monitor) ---
MONITOR_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ESP32 Live Hearing Monitor</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 16px; }
  .wrap { max-width: 720px; margin: 0 auto; }
  .top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }
  h1 { font-size: 1.3rem; margin: 0; color: #38bdf8; }
  a.nav { color: #93c5fd; text-decoration: none; font-size: .9rem; border: 1px solid #334155; padding: 6px 12px; border-radius: 8px; }
  a.nav:hover { background: #1e293b; }
  .bar { background: #1e293b; border-radius: 12px; padding: 14px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 14px; }
  input[type=password] { flex: 1; min-width: 170px; background: #0f172a; color: #f8fafc; border: 1px solid #334155; border-radius: 8px; padding: 8px 10px; }
  button { cursor: pointer; border: none; border-radius: 8px; padding: 8px 12px; font-weight: 600; background: #0284c7; color: #fff; }
  button.sec { background: #334155; }
  button.danger { background: #b91c1c; }
  .status { font-size: .85rem; color: #94a3b8; margin-bottom: 10px; }
  .card { background: #1e293b; border-radius: 12px; padding: 14px; margin-bottom: 12px; border-left: 4px solid #38bdf8; }
  .card.IGNORED, .card.DROPPED_QUIET { border-left-color: #64748b; opacity: .88; }
  .card.UNCLEAR { border-left-color: #f59e0b; }
  .card.REPLIED, .card.WAKE_ONLY { border-left-color: #22c55e; }
  .meta { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: .8rem; color: #94a3b8; margin-bottom: 8px; }
  .badge { padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: .75rem; background: #334155; color: #f8fafc; }
  .b-REPLIED, .b-WAKE_ONLY { background: #166534; color: #dcfce7; }
  .b-UNCLEAR { background: #92400e; color: #fef3c7; }
  .b-IGNORED, .b-DROPPED_QUIET { background: #334155; color: #cbd5e1; }
  .b-emo { background: #1d4ed8; color: #dbeafe; }
  .line { margin: 6px 0; font-size: .95rem; line-height: 1.4; }
  .lbl { color: #94a3b8; font-weight: 600; margin-right: 6px; }
  .heard { color: #fef08a; font-weight: 600; }
  .reply { color: #86efac; }
  .audio-row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; align-items: center; }
  .audio-box { flex: 1; min-width: 240px; background: #0f172a; padding: 8px; border-radius: 8px; }
  .audio-box span { display: block; font-size: .75rem; color: #94a3b8; margin-bottom: 4px; }
  audio { width: 100%; height: 32px; }
  .empty { text-align: center; color: #64748b; padding: 30px; background: #1e293b; border-radius: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <h1>ESP32 Live Hearing Monitor</h1>
    <a class="nav" href="/tune">Voice Clarity Tuner &rarr;</a>
  </div>

  <div class="bar">
    <input id="token" type="password" placeholder="Enter APP_TOKEN (e.g. thanhdeptrai)" />
    <button onclick="saveTokenAndFetch(true)">Connect</button>
    <button class="sec" onclick="toggleAuto()" id="autoBtn">Auto: ON</button>
    <button class="danger" onclick="clearLogs()">Clear</button>
  </div>

  <div class="status" id="status">Enter your APP_TOKEN and click Connect.</div>
  <div id="list"></div>
</div>

<script>
let autoRefresh = true;
let lastSig = "";

function esc(s) {
  return String(s || "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

function getToken() {
  return document.getElementById("token").value.trim();
}

function toggleAuto() {
  autoRefresh = !autoRefresh;
  document.getElementById("autoBtn").textContent = "Auto: " + (autoRefresh ? "ON" : "OFF");
}

function saveTokenAndFetch(force = false) {
  const t = getToken();
  localStorage.setItem("esp32_app_token", t);
  fetchLogs(force);
}

async function clearLogs() {
  const t = getToken();
  await fetch("/api/monitor/clear", { method: "POST", headers: { "X-App-Token": t } });
  lastSig = "";
  fetchLogs(true);
}

async function fetchLogs(force = false) {
  const t = getToken();
  const status = document.getElementById("status");
  if (!t) {
    status.textContent = "Enter your APP_TOKEN to view live microphone captures.";
    return;
  }

  try {
    const res = await fetch("/api/monitor", { headers: { "X-App-Token": t } });
    if (!res.ok) {
      status.textContent = "Auth error (" + res.status + ") — check APP_TOKEN.";
      return;
    }
    const items = await res.json();
    const sig = items.map(x => x.id + ":" + x.status).join(",");
    status.textContent = "Connected (" + items.length + " recent clips) • Updated " + new Date().toLocaleTimeString();

    if (!force && sig === lastSig) return;
    lastSig = sig;

    const list = document.getElementById("list");
    if (items.length === 0) {
      list.innerHTML = '<div class="empty">No audio received yet. Say "Nova" or hold BOOT on your ESP32!</div>';
      return;
    }

    const qTok = encodeURIComponent(t);
    list.innerHTML = items.map(it => `
      <div class="card ${esc(it.status)}">
        <div class="meta">
          <span class="badge b-${esc(it.status)}">${esc(it.status)}</span>
          ${it.emotion ? `<span class="badge b-emo">${esc(it.emotion.toUpperCase())}</span>` : ""}
          <span>#${it.id} • ${esc(it.time)}</span>
          <span>Mode: ${esc(it.mode)}</span>
          <span>${it.duration_s}s • RMS:${it.rms} • Peak:${it.peak}</span>
        </div>
        <div class="line"><span class="lbl">Robot heard:</span><span class="heard">${esc(it.heard)}</span></div>
        ${it.reply ? `<div class="line"><span class="lbl">Robot replied:</span><span class="reply">${esc(it.reply)}</span></div>` : ""}
        <div class="audio-row">
          ${it.has_clean ? `
            <div class="audio-box">
              <span>Cleaned Audio (sent to Gemini)</span>
              <audio controls preload="none" src="/api/monitor/${it.id}/audio?kind=clean&token=${qTok}"></audio>
            </div>` : ""}
          ${it.has_raw ? `
            <div class="audio-box">
              <span>Raw INMP441 Mic Audio</span>
              <audio controls preload="none" src="/api/monitor/${it.id}/audio?kind=raw&token=${qTok}"></audio>
            </div>` : ""}
        </div>
      </div>
    `).join("");
  } catch (err) {
    status.textContent = "Connection error: " + err;
  }
}

document.getElementById("token").value = localStorage.getItem("esp32_app_token") || "";
if (getToken()) fetchLogs(true);
setInterval(() => { if (autoRefresh && getToken()) fetchLogs(false); }, 2500);
</script>
</body>
</html>
"""


# --- Web Voice Tuner UI (/tune) ---
TUNER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ESP32 Voice Clarity Tuner</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 16px; }
  .card { max-width: 560px; margin: 0 auto; background: #1e293b; border-radius: 14px; padding: 20px; box-shadow: 0 10px 30px rgba(0,0,0,.35); }
  .top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }
  h1 { font-size: 1.25rem; margin: 0; color: #38bdf8; }
  a.nav { color: #93c5fd; text-decoration: none; font-size: .85rem; border: 1px solid #334155; padding: 5px 10px; border-radius: 8px; }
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
  <div class="top">
    <h1>ESP32 Voice Clarity Tuner</h1>
    <a class="nav" href="/monitor">Hearing Monitor &rarr;</a>
  </div>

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
    status.textContent = "Saved live! Now press BOOT on your ESP32 to hear these settings.";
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
    return {
        "status": "ok",
        "wake_words": WAKE_WORDS,
        "tuner": "/tune",
        "monitor": "/monitor",
        "emotions": sorted(VALID_EMOTIONS),
    }


@app.get("/monitor", response_class=HTMLResponse)
async def hearing_monitor_page():
    return HTMLResponse(content=MONITOR_HTML)


@app.get("/api/monitor")
async def get_hearing_logs(request: Request):
    if not check_token(request, allow_query=True):
        return Response(content="Unauthorized", status_code=401)

    summary = [
        {k: v for k, v in item.items() if k not in ("raw_wav", "clean_wav")}
        for item in HEARING_HISTORY
    ]
    return JSONResponse(content=summary)


@app.post("/api/monitor/clear")
async def clear_hearing_logs(request: Request):
    if not check_token(request, allow_query=True):
        return Response(content="Unauthorized", status_code=401)
    HEARING_HISTORY.clear()
    CHAT_HISTORY.clear()
    return {"cleared": True}


@app.get("/api/monitor/{event_id}/audio")
async def get_hearing_audio(event_id: int, request: Request, kind: str = "clean"):
    if not check_token(request, allow_query=True):
        return Response(content="Unauthorized", status_code=401)

    for item in HEARING_HISTORY:
        if item["id"] == event_id:
            data = item["raw_wav"] if kind == "raw" else item["clean_wav"]
            if len(data) <= 44:
                return Response(content="No audio stored", status_code=404)
            return Response(content=data, media_type="audio/wav")
    return Response(content="Not found", status_code=404)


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
    """Always speaks the fixed startup introduction when Wi-Fi connects."""
    if not check_token(request):
        return Response(content="Unauthorized", status_code=401)

    cfg = dict(VOICE_CONFIG)
    if not str(cfg.get("voice", "")).startswith("vi-VN"):
        cfg["voice"] = "vi-VN-HoaiMyNeural"

    CHAT_HISTORY.clear()
    CHAT_HISTORY.append(("(Robot vừa khởi động và kết nối Wi-Fi)", INTRO_TEXT))
    print(f"[Greeting] Nova: {INTRO_TEXT}")
    return await pack_reply(INTRO_TEXT, follow_up=True, emotion="happy", cfg=cfg)


@app.get("/idle-talk")
async def idle_talk_endpoint(request: Request):
    """Proactively speaks a calm, autism-friendly school prompt after idle silence."""
    if not check_token(request):
        return Response(content="Unauthorized", status_code=401)

    avoid_block = ""
    if IDLE_TALK_HISTORY:
        avoid_block = "Do NOT repeat these recent lines:\n- " + "\n- ".join(IDLE_TALK_HISTORY) + "\n\n"

    prompt = (
        f"{format_chat_history()}"
        f"{avoid_block}"
        "You are Nova, a warm, empathetic AI robot at school raising awareness about children with autism in school. "
        "It has been quiet for a while.\n"
        "Share ONE brief, respectful, positive insight or practical tip in Vietnamese about understanding and supporting "
        "autistic students at school (such as respecting quiet spaces, using clear and patient communication, "
        "noticing their unique strengths, or being an inclusive classmate), and end with a short thoughtful question.\n"
        "Start with EXACTLY ONE emotion tag from [HAPPY], [LOVE], or [NEUTRAL], "
        "followed by 1-2 natural Vietnamese sentences (max 160 chars, plain text, no markdown or emojis)."
    )

    emotion = "happy"
    clean_body = ""
    for model_name in MODELS_TO_TRY:
        try:
            ai_res = client.models.generate_content(model=model_name, contents=prompt)
            raw_text = (ai_res.text or "").strip().replace("\n", " ")
            if raw_text:
                emotion, _, clean_body = parse_tags_and_text(raw_text)
                if emotion not in ("happy", "love", "neutral"):
                    emotion = "neutral"
                break
        except Exception as err:
            print(f"Idle talk model {model_name} failed: {err}")

    if not clean_body:
        emotion, clean_body = random.choice(FALLBACK_IDLE_PROMPTS)

    IDLE_TALK_HISTORY.append(clean_body)
    CHAT_HISTORY.append(("(Im lặng)", clean_body))
    print(f"[Idle] Nova [{emotion}]: {clean_body}")

    log_hearing_event(
        mode="Idle",
        status="IDLE_TALK",
        heard="(im lặng)",
        emotion=emotion,
        reply=clean_body,
        stats={"duration_s": 0.0, "rms": 0.0, "peak": 0.0},
        raw_wav=b"",
        clean_wav=b"",
    )

    return await pack_reply(clean_body, follow_up=True, emotion=emotion)
async def greeting_endpoint(request: Request):
    """Spoken automatically when the ESP32 connects to Wi-Fi successfully."""
    if not check_token(request):
        return Response(content="Unauthorized", status_code=401)

    cfg = dict(VOICE_CONFIG)
    if not str(cfg.get("voice", "")).startswith("vi-VN"):
        cfg["voice"] = "vi-VN-HoaiMyNeural"

    CHAT_HISTORY.clear()
    CHAT_HISTORY.append(("(Robot vừa khởi động và kết nối Wi-Fi)", INTRO_TEXT))
    return await pack_reply(INTRO_TEXT, follow_up=True, emotion="happy", cfg=cfg)


@app.post("/chat")
async def chat_endpoint(request: Request):
    try:
        if not check_token(request):
            return Response(content="Unauthorized", status_code=401)

        skip_wake = request.headers.get("x-skip-wakeword") == "1"
        mode_label = "BOOT / Follow-up" if skip_wake else "Wake-word"

        raw_pcm = await request.body()
        raw_wav = pcm16_to_wav(raw_pcm, sample_rate=16000) if len(raw_pcm) >= 2 else b""
        cleaned_pcm, has_speech, stats = clean_mic_pcm16k(raw_pcm)

        if not has_speech:
            if skip_wake:
                print(f"[{mode_label}] Too quiet (RMS={stats['rms']:.4f}) -> Xin mời nói lại!")
                log_hearing_event(
                    mode=mode_label, status="UNCLEAR",
                    heard="(âm thanh quá nhỏ / chỉ có tiếng ồn nền)",
                    emotion="confused", reply="Xin mời nói lại!",
                    stats=stats, raw_wav=raw_wav, clean_wav=b"",
                )
                return await pack_reply("Xin mời nói lại!", follow_up=True, emotion="confused", unclear=True)

            print(f"[{mode_label}] Dropped quiet/rumble clip (RMS={stats['rms']:.4f})")
            log_hearing_event(
                mode=mode_label, status="DROPPED_QUIET",
                heard="(quá nhỏ / chỉ có tạp âm nền - bỏ qua trước khi gọi AI)",
                emotion="", reply="",
                stats=stats, raw_wav=raw_wav, clean_wav=b"",
            )
            return Response(content=b"\x00\x00\x00\x00", media_type="application/octet-stream")

        wav_bytes = pcm16_to_wav(cleaned_pcm, sample_rate=16000)
        history_block = format_chat_history()

        talkative_rules = (
            "You are Nova, a warm, curious, expressive, and talkative AI companion robot.\n"
            "Start REPLY with EXACTLY ONE emotion tag from "
            "[HAPPY], [SAD], [ANGRY], [SURPRISED], [LOVE], [CONFUSED], [SLEEPY], [NEUTRAL] "
            "matching the speaker's words and voice tone.\n"
            "- If the speaker is saying goodbye or telling you to stop/rest (e.g. 'tạm biệt', 'thôi nghỉ đi', 'bye'), "
            "add [END] right after the emotion tag and say a warm short goodbye without asking a question.\n"
            "- Otherwise, reply naturally in the same language (prefer Vietnamese if spoken in Vietnamese) "
            "in 2-3 lively conversational sentences (about 140-260 characters total, plain text, no markdown or emojis). "
            "Share an enthusiastic thought or friendly reaction, and ALWAYS end with a curious follow-up question "
            "to keep the conversation going.\n"
        )

        if skip_wake:
            prompt = (
                f"{history_block}"
                "Listen carefully to the audio clip (Vietnamese or English), analyzing BOTH the words "
                "and the speaker's voice tone/emotion.\n"
                "Respond in EXACTLY 2 lines:\n"
                "HEARD: <exact verbatim words you heard, or '(silence/noise)' if unintelligible>\n"
                "REPLY: <one of the options below>\n"
                "Options for REPLY:\n"
                "1. If the audio is too quiet, muffled, noisy, or you cannot hear/understand clearly what "
                "the speaker said, write ONLY: UNCLEAR\n"
                f"2. {talkative_rules}"
                "Example:\n"
                "HEARD: Hôm nay mình đi học hơi mệt\n"
                "REPLY: [SAD] Ồ, nghe thương bạn quá, chắc hôm nay trên lớp nhiều bài vở lắm đúng không? "
                "Bạn đã ăn gì ngon để nạp lại năng lượng chưa, hay để mình kể chuyện cười cho bạn đỡ mệt nhé?"
            )
        else:
            prompt = (
                f"{history_block}"
                f"Listen carefully to the audio clip (Vietnamese or English), analyzing BOTH the words "
                f"and the speaker's voice tone/emotion.\n"
                f"The wake words are: {', '.join(WAKE_WORDS)} "
                f"(accept phonetically close pronunciations like 'No va oi', 'Lova oi', 'Hey No va').\n"
                "Respond in EXACTLY 2 lines:\n"
                "HEARD: <exact verbatim words you heard, or '(silence/noise)' if none>\n"
                "REPLY: <one of the options below>\n"
                "Options for REPLY:\n"
                "1. If the speaker does NOT say a wake word (or it is just background noise/chatter), write ONLY: IGNORE\n"
                "2. If the speaker ONLY says the wake word with no question or request, write ONLY: WAKE_ONLY\n"
                "3. If the speaker says the wake word followed by speech that is too muffled, cut off, or unclear "
                "to understand accurately, write ONLY: UNCLEAR\n"
                f"4. Ignore the wake word and follow these rules: {talkative_rules}"
                "Example:\n"
                "HEARD: Nova ơi mình vừa làm xong bài tập lớn rồi\n"
                "REPLY: [HAPPY] Ôi tuyệt vời quá, chúc mừng bạn đã hoàn thành xong nhé! "
                "Chắc bạn đã đầu tư rất nhiều công sức cho bài đó nhỉ, phần nào làm bạn thấy tâm đắc nhất thế?"
            )

        audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")

        raw_ai_text = None
        last_err = None
        for model_name in MODELS_TO_TRY:
            try:
                ai_res = client.models.generate_content(
                    model=model_name,
                    contents=[prompt, audio_part],
                )
                raw_ai_text = (ai_res.text or "").strip()
                break
            except Exception as err:
                print(f"Model {model_name} failed: {err}")
                last_err = err

        if not raw_ai_text:
            raise last_err

        heard_text, reply_line = parse_heard_and_reply(raw_ai_text)
        emotion, end_chat, clean_body = parse_tags_and_text(reply_line)
        tag = clean_body.strip(" .!\"'").upper()

        print(f"[{mode_label}] Heard: {heard_text} | RawReply: {reply_line}")

        if tag == "IGNORE":
            if skip_wake:
                log_hearing_event(mode_label, "UNCLEAR", heard_text, "confused", "Xin mời nói lại!", stats, raw_wav, wav_bytes)
                return await pack_reply("Xin mời nói lại!", follow_up=True, emotion="confused", unclear=True)
            log_hearing_event(mode_label, "IGNORED", heard_text, "", "", stats, raw_wav, wav_bytes)
            return Response(content=b"\x00\x00\x00\x00", media_type="application/octet-stream")

        if tag == "UNCLEAR" or not clean_body:
            log_hearing_event(mode_label, "UNCLEAR", heard_text, "confused", "Xin mời nói lại!", stats, raw_wav, wav_bytes)
            return await pack_reply("Xin mời nói lại!", follow_up=True, emotion="confused", unclear=True)

        if tag == "WAKE_ONLY":
            wake_reply = "Mình nghe đây! Hôm nay bạn muốn trò chuyện hay hỏi mình điều gì nào?"
            CHAT_HISTORY.append((heard_text, wake_reply))
            log_hearing_event(mode_label, "WAKE_ONLY", heard_text, "happy", wake_reply, stats, raw_wav, wav_bytes)
            return await pack_reply(wake_reply, follow_up=True, emotion="happy")

        # Save to short-term conversation memory
        if end_chat:
            CHAT_HISTORY.clear()
        else:
            CHAT_HISTORY.append((heard_text, clean_body))

        log_hearing_event(mode_label, "REPLIED", heard_text, emotion, clean_body, stats, raw_wav, wav_bytes)
        # Keep listening for the user's answer to Nova's follow-up question unless [END]
        return await pack_reply(clean_body, follow_up=not end_chat, emotion=emotion)

    except Exception as e:
        traceback.print_exc()
        return Response(content=str(e), status_code=500)
