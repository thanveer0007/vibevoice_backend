import io
import os
import uuid
import hmac
from contextlib import asynccontextmanager

import librosa
import numpy as np
import soundfile as sf
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from supabase import create_client
from transformers import  AutoFeatureExtractor,AutoModelForAudioClassification


load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
# Supabase now recommends sb_secret_... keys for backend use.
# SUPABASE_SERVICE_ROLE_KEY is supported for existing projects using a legacy key.
SUPABASE_KEY = (
    os.getenv("SUPABASE_SECRET_KEY")
    or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    or ""
).strip()
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "emotion-recordings").strip()
API_KEY = os.getenv("API_KEY", "").strip()

if not SUPABASE_URL or not SUPABASE_KEY or not API_KEY:
    raise RuntimeError(
        "Missing settings. Set SUPABASE_URL, SUPABASE_SECRET_KEY "
        "(or SUPABASE_SERVICE_ROLE_KEY), and API_KEY in your .env file."
    )

MODEL_NAME = "Dpngtm/wav2vec2-emotion-recognition"
TARGET_SAMPLE_RATE = 16000
MAX_FILE_BYTES = 15 * 1024 * 1024
MIN_DURATION_SECONDS = 1.0
MAX_DURATION_SECONDS = 60.0

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
processor = None
model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global processor, model
    print(f"Loading speech-emotion model: {MODEL_NAME}")
    processor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    print(f"Model loaded on {device}; API is starting.")
    yield


app = FastAPI(title="Emotion Meter Backend", version="1.0.0", lifespan=lifespan)


def check_api_key(provided_key: str | None) -> None:
    if not provided_key or not hmac.compare_digest(provided_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def analyze_audio(audio_bytes: bytes):
    try:
        audio, sample_rate = sf.read(
            io.BytesIO(audio_bytes), dtype="float32", always_2d=True
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Could not read this audio. Upload a valid WAV recording.",
        ) from exc

    if audio.size == 0 or sample_rate <= 0:
        raise HTTPException(status_code=400, detail="The audio file is empty or invalid.")

    # Average channels to mono.
    mono = audio.mean(axis=1)
    duration = len(mono) / float(sample_rate)

    if not MIN_DURATION_SECONDS <= duration <= MAX_DURATION_SECONDS:
        raise HTTPException(
            status_code=400,
            detail="Recording duration must be between 1 and 60 seconds.",
        )
    if not np.isfinite(mono).all():
        raise HTTPException(status_code=400, detail="Audio contains invalid sample values.")

    if sample_rate != TARGET_SAMPLE_RATE:
        mono = librosa.resample(
            mono, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE
        )

    inputs = processor(
        mono, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt"
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    id_to_label = model.config.id2label
    scores = {}
    for index, probability in enumerate(probabilities):
        label = id_to_label.get(index, id_to_label.get(str(index), f"class_{index}"))
        scores[str(label).lower()] = float(probability)

    emotion = max(scores, key=scores.get)
    return emotion, scores[emotion], scores, duration


@app.get("/")
def home():
    return {"message": "Emotion Meter backend is running", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    check_api_key(x_api_key)

    # Limit the bytes read, rather than trusting the supplied file size.
    audio_bytes = await file.read(MAX_FILE_BYTES + 1)
    await file.close()

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="No audio was uploaded.")
    if len(audio_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Maximum upload size is 15 MB.")

    # Option B: analyze first, then save the audio and analysis result.
    emotion, confidence, scores, duration = analyze_audio(audio_bytes)

    recording_id = str(uuid.uuid4())
    storage_path = f"recordings/{recording_id}.wav"

    try:
        supabase.storage.from_(SUPABASE_BUCKET).upload(
            path=storage_path,
            file=audio_bytes,
            file_options={"content-type": "audio/wav", "upsert": "false"},
        )
    except Exception as e:
        print(
            "SUPABASE STORAGE UPLOAD ERROR:",
            repr(e),
            flush=True,
        )
        raise HTTPException(
            status_code=502,
            detail="Could not save the audio to Supabase Storage.",
        )

    row = {
        "id": recording_id,
        "storage_path": storage_path,
        "emotion": emotion,
        "confidence": confidence,
        "scores": scores,
        "duration_seconds": duration,
    }

    try:
        supabase.table("recordings").insert(row).execute()
    except Exception as exc:
        # Attempt to remove uploaded audio if the metadata insert fails.
        try:
            supabase.storage.from_(SUPABASE_BUCKET).remove([storage_path])
        except Exception:
            pass
        raise HTTPException(
            status_code=502,
            detail="The audio was analyzed, but saving the database result failed.",
        ) from exc

    return {
        "recording_id": recording_id,
        "emotion": emotion,
        "confidence": confidence,
        "scores": scores,
        "duration_seconds": round(duration, 2),
        "storage_path": storage_path,
    }
