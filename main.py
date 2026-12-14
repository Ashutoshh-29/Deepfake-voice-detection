"""Deepfake Voice Detection System - FastAPI app.

Serves the web pages (Jinja2 + Bootstrap), runs the trained CNN on uploaded
audio, and stores each prediction in SQLite.
"""
import io
import os
from datetime import timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import torch
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database import Prediction, SessionLocal, init_db
from model_def import N_SAMPLES, SpoofCNN, fix_length, load_audio, to_logmel, to_mfcc_stats

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pt"
STATIC_DIR = BASE_DIR / "static"

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ADMIN_KEY = os.environ.get("ADMIN_KEY")  # optional: protects /history if set

app = FastAPI(title="Deepfake Voice Detection System")
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Times are stored in UTC; show them in Indian Standard Time (UTC+5:30) on the pages.
IST = timezone(timedelta(hours=5, minutes=30))
templates.env.filters["ist"] = lambda dt: (
    dt.replace(tzinfo=timezone.utc).astimezone(IST).strftime("%d-%m-%Y %I:%M:%S %p")
)
init_db()

if not (STATIC_DIR / "bootstrap.min.css").exists():
    print("WARNING: static/bootstrap.min.css is missing - the pages will look unstyled.")

# ---- Load the trained model once at startup ----
model = SpoofCNN()
model_loaded = False
if MODEL_PATH.exists():
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    model_loaded = True


# ---- Optional second algorithm: Random Forest on MFCC statistics (made by train_rf.py) ----
RF_PATH = BASE_DIR / "rf_model.joblib"
rf_model = None
if RF_PATH.exists():
    try:
        rf_model = joblib.load(RF_PATH)
    except Exception as e:  # e.g. scikit-learn version mismatch
        print(f"WARNING: could not load rf_model.joblib ({e}). Continuing with the CNN only.")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def split_windows(y):
    """Cut the audio into 4 s windows (at most 5)."""
    chunks = [y[i:i + N_SAMPLES] for i in range(0, len(y), N_SAMPLES)][:5]
    if len(chunks) > 1 and len(chunks[-1]) < N_SAMPLES // 2:
        chunks = chunks[:-1]  # drop a tiny trailing piece
    return chunks


def predict_probs(y):
    """Algorithm 1 (CNN): average the predictions of all windows.

    Returns a tensor [p_real, p_fake].
    """
    chunks = split_windows(y)
    feats = np.stack([to_logmel(fix_length(c)) for c in chunks])
    x = torch.tensor(feats).unsqueeze(1)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1).mean(0)


def rf_probs(y):
    """Algorithm 2 (Random Forest): MFCC statistics of each window, averaged.

    Returns an array [p_real, p_fake].
    """
    feats = np.stack([to_mfcc_stats(fix_length(c)) for c in split_windows(y)])
    return rf_model.predict_proba(feats).mean(axis=0)


# ---- Pages ----
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request, "index.html",
        {"model_loaded": model_loaded, "max_mb": MAX_UPLOAD_BYTES // (1024 * 1024)},
    )


@app.get("/history", response_class=HTMLResponse)
def history(
    request: Request,
    key: str | None = Query(None),
    db: Session = Depends(get_db),
):
    if ADMIN_KEY and key != ADMIN_KEY:
        raise HTTPException(status_code=403, detail="Admin key required: open /history?key=YOUR_KEY")

    rows = db.scalars(select(Prediction).order_by(Prediction.id.desc()).limit(100)).all()
    total = db.scalar(select(func.count()).select_from(Prediction)) or 0
    fake_total = db.scalar(
        select(func.count()).select_from(Prediction).where(Prediction.label == "fake")
    ) or 0
    return templates.TemplateResponse(
        request, "history.html",
        {"rows": rows, "total": total, "fake_total": fake_total, "real_total": total - fake_total},
    )


# ---- API ----
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_loaded}


@app.post("/predict")
async def predict(audio: UploadFile = File(...), db: Session = Depends(get_db)):
    if not model_loaded:
        return JSONResponse(status_code=503, content={"error": "Model file (model.pt) not found on the server."})

    # 1. Validate the upload (format + size)
    filename = os.path.basename(audio.filename or "upload")
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return JSONResponse(
            status_code=400,
            content={"error": f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"},
        )

    data = await audio.read(MAX_UPLOAD_BYTES + 1)
    if len(data) == 0:
        return JSONResponse(status_code=400, content={"error": "The uploaded file is empty."})
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse(
            status_code=413,
            content={"error": f"File too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."},
        )

    # 2. Decode audio
    try:
        y = load_audio(io.BytesIO(data))
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Could not decode this audio file. Is it a valid recording?"})

    # 3. Classify
    probs = predict_probs(y)
    p_real, p_fake = probs[0].item(), probs[1].item()
    label = "fake" if p_fake > p_real else "real"
    confidence = round(max(p_real, p_fake), 4)

    result = {"label": label, "confidence": confidence, "filename": filename,
              "models": {"cnn": {"label": label, "confidence": confidence}}}

    # 3b. Second algorithm (only if rf_model.joblib exists). The CNN stays the main verdict.
    if rf_model is not None:
        try:
            rp = rf_probs(y)
            rf_label = "fake" if rp[1] > rp[0] else "real"
            result["models"]["random_forest"] = {"label": rf_label, "confidence": round(float(max(rp)), 4)}
            result["agree"] = rf_label == label
        except Exception as e:
            print(f"WARNING: Random Forest prediction failed ({e}).")

    # 4. Store in history (the CNN result)
    db.add(Prediction(filename=filename[:255], label=label, confidence=confidence))
    db.commit()

    return result
