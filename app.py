# app.py
import os
from io import BytesIO
import wave
import numpy as np

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from TTS.api import TTS

# ----- Config -----
MODEL_NAME = os.getenv("TTS_MODEL_NAME", "tts_models/en/ljspeech/tacotron2-DDC")
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*")  # e.g., "https://your-frontend.vercel.app"

app = FastAPI(title="FriendAI Voice Backend", version="1.0.0")

# CORS so your frontend can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOWED_ORIGINS.split(",")] if ALLOWED_ORIGINS != "*" else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

tts = None

@app.on_event("startup")
def load_model():
    """Load the TTS model once when the service starts."""
    global tts
    try:
        tts_obj = TTS(model_name=MODEL_NAME, progress_bar=False, gpu=False)  # CPU on free tier
        _ = tts_obj.tts("ready")  # tiny warmup
        tts = tts_obj
        print(f"[Voice] Loaded model: {MODEL_NAME}")
    except Exception as e:
        print(f"[Voice] Failed to load model: {e}")
        raise

@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_NAME}

@app.get("/warmup")
def warmup():
    try:
        _ = tts.tts("ready")
        return {"ok": True}
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e)})

@app.get("/speak")
def speak(text: str = Query(..., min_length=1, max_length=800)):
    """Return a WAV stream for the given text."""
    if tts is None:
        raise HTTPException(status_code=503, detail="TTS not ready yet. Try again in a moment.")

    safe_text = text.strip()
    if not safe_text:
        raise HTTPException(status_code=400, detail="Empty text.")

    try:
        wav = tts.tts(safe_text)  # numpy float32 array in [-1, 1]
        sr = tts.synthesizer.output_sample_rate

        # Convert to 16-bit PCM and write to a WAV buffer (no external libs)
        audio_int16 = (np.array(wav) * 32767).astype(np.int16)
        buf = BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)     # 16-bit
            wf.setframerate(sr)
            wf.writeframes(audio_int16.tobytes())
        buf.seek(0)

        return StreamingResponse(buf, media_type="audio/wav", headers={"Cache-Control": "no-store"})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS error: {e}")
