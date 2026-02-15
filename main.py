"""
Multi-Modal AI Microservice
============================
A free, self-hosted FastAPI microservice providing:
  - Speech-to-Text (OpenAI Whisper)
  - Text Translation (Helsinki-NLP Opus-MT)
  - Image Description (Salesforce BLIP)

All models run locally — no external API calls or fees required.
"""

import io
import os
import logging
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import torch
import whisper
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from pydub import AudioSegment
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    MarianMTModel,
    MarianTokenizer,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("ai-microservice")

# ---------------------------------------------------------------------------
# Global model containers (populated at startup)
# ---------------------------------------------------------------------------
DEVICE: torch.device = torch.device("cpu")

whisper_model: Optional[whisper.Whisper] = None

blip_processor: Optional[BlipProcessor] = None
blip_model: Optional[BlipForConditionalGeneration] = None

# Translation models are cached dynamically per language pair
translation_cache: dict[str, dict] = {}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
WHISPER_MODEL_ID = os.getenv("WHISPER_MODEL", "base")  # tiny, base, small, medium, large
BLIP_MODEL_ID = os.getenv("BLIP_MODEL", "Salesforce/blip-image-captioning-base")
DEFAULT_SRC_LANG = os.getenv("DEFAULT_SRC_LANG", "en")
DEFAULT_TGT_LANG = os.getenv("DEFAULT_TGT_LANG", "fr")
WHISPER_SAMPLE_RATE = 16_000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _select_device() -> torch.device:
    """Pick the best available device (CUDA > CPU)."""
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        logger.info("CUDA GPU detected — using %s", torch.cuda.get_device_name(0))
    else:
        dev = torch.device("cpu")
        logger.info("No CUDA GPU detected — falling back to CPU")
    return dev


def _load_whisper(device: torch.device) -> None:
    global whisper_model
    logger.info("Loading Whisper model: %s …", WHISPER_MODEL_ID)
    whisper_model = whisper.load_model(WHISPER_MODEL_ID, device=device)
    logger.info("Whisper model loaded successfully.")


def _load_blip(device: torch.device) -> None:
    global blip_processor, blip_model
    logger.info("Loading BLIP model: %s …", BLIP_MODEL_ID)
    blip_processor = BlipProcessor.from_pretrained(BLIP_MODEL_ID)
    blip_model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL_ID).to(device)
    blip_model.eval()
    logger.info("BLIP model loaded successfully.")


def _get_translation_model(src: str, tgt: str):
    """
    Return (tokenizer, model) for the requested language pair.
    Models are downloaded on first request and cached for subsequent calls.
    """
    key = f"{src}-{tgt}"
    if key in translation_cache:
        return translation_cache[key]["tokenizer"], translation_cache[key]["model"]

    model_name = f"Helsinki-NLP/opus-mt-{src}-{tgt}"
    logger.info("Loading translation model: %s …", model_name)
    try:
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name).to(DEVICE)
        model.eval()
    except Exception as exc:
        logger.error("Failed to load translation model %s: %s", model_name, exc)
        raise HTTPException(
            status_code=400,
            detail=(
                f"Translation model for '{src}' → '{tgt}' could not be loaded. "
                f"Model '{model_name}' may not exist on Hugging Face. "
                "Check https://huggingface.co/Helsinki-NLP for available pairs."
            ),
        ) from exc

    translation_cache[key] = {"tokenizer": tokenizer, "model": model}
    logger.info("Translation model %s loaded and cached.", model_name)
    return tokenizer, model


# Pydub format names for common extensions (ffmpeg handles decoding)
AUDIO_FORMAT_MAP = {
    "mp3": "mp3",
    "ogg": "ogg",
    "oga": "ogg",
    "opus": "opus",
    "wav": "wav",
    "flac": "flac",
    "m4a": "mp4",
    "aac": "aac",
    "wma": "wma",
}


def _convert_audio_to_wav_16k(audio_bytes: bytes, filename: str) -> torch.Tensor:
    """
    Accept raw audio bytes (MP3, OGG, WAV, FLAC, M4A, etc.), convert to 16 kHz
    mono, and return a 1-D float32 tensor.
    Uses pydub (ffmpeg) — no torchaudio/TorchCodec dependency.
    """
    ext = os.path.splitext(filename)[1].lstrip(".").lower() if filename else ""
    fmt = AUDIO_FORMAT_MAP.get(ext, "mp3" if ext in ("", "bin") else ext)

    try:
        audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes), format=fmt)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode audio file (format={fmt}): {exc}",
        ) from exc

    # Resample to 16 kHz mono
    audio_segment = audio_segment.set_frame_rate(WHISPER_SAMPLE_RATE).set_channels(1)

    # Get samples directly from pydub (avoids torchaudio.load / TorchCodec)
    samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32) / 32768.0
    return torch.from_numpy(samples)


# ---------------------------------------------------------------------------
# Application lifespan — load models once
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global DEVICE
    DEVICE = _select_device()
    _load_whisper(DEVICE)
    _load_blip(DEVICE)
    # Pre-load the default translation pair
    _get_translation_model(DEFAULT_SRC_LANG, DEFAULT_TGT_LANG)
    logger.info("✅ All models loaded — microservice is ready.")
    yield
    logger.info("Shutting down microservice …")


app = FastAPI(
    title="Multi-Modal AI Microservice",
    description=(
        "Free, self-hosted endpoints for Speech-to-Text, "
        "Translation, and Image Description."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
async def health_check():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "models": {
            "whisper": WHISPER_MODEL_ID,
            "blip": BLIP_MODEL_ID,
        },
    }


# ---------------------------------------------------------------------------
# POST /stt — Speech-to-Text
# ---------------------------------------------------------------------------
@app.post("/stt", tags=["Speech-to-Text"])
async def speech_to_text(
    file: UploadFile = File(..., description="Audio file (MP3, WAV, OGG, FLAC, …)"),
    language: Optional[str] = Form(None, description="ISO-639-1 language code (e.g. 'en', 'ar'). Leave empty for auto-detect."),
):
    """
    Upload an audio file and receive a text transcription powered by
    OpenAI Whisper.
    """
    logger.info("STT request — file=%s, language=%s", file.filename, language)

    if whisper_model is None:
        raise HTTPException(status_code=503, detail="Whisper model not loaded.")

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        waveform = _convert_audio_to_wav_16k(audio_bytes, file.filename or "audio.mp3")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Audio conversion failed")
        raise HTTPException(status_code=500, detail=f"Audio conversion error: {exc}") from exc

    try:
        audio_np = waveform.numpy().astype(np.float32)
        transcribe_kwargs: dict = {}
        if language:
            transcribe_kwargs["language"] = language
        result = whisper_model.transcribe(audio_np, **transcribe_kwargs)
        transcription = (result.get("text") or "").strip()
    except Exception as exc:
        logger.exception("Whisper inference failed")
        raise HTTPException(status_code=500, detail=f"Transcription error: {exc}") from exc

    logger.info("STT result (first 120 chars): %s", transcription[:120])
    return {"text": transcription, "language": language or "auto-detected"}


# ---------------------------------------------------------------------------
# POST /translate — Text Translation
# ---------------------------------------------------------------------------
@app.post("/translate", tags=["Translation"])
async def translate_text(
    text: str = Form(..., description="Text to translate"),
    source_lang: str = Form("en", description="Source language ISO code"),
    target_lang: str = Form("fr", description="Target language ISO code"),
):
    """
    Translate text between languages using Helsinki-NLP Opus-MT models.
    Language pairs are loaded dynamically on first use.
    """
    logger.info(
        "Translation request — src=%s, tgt=%s, text_len=%d",
        source_lang, target_lang, len(text),
    )

    if not text.strip():
        raise HTTPException(status_code=400, detail="Text must not be empty.")

    tokenizer, model = _get_translation_model(source_lang, target_lang)

    try:
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        with torch.no_grad():
            translated_ids = model.generate(**inputs)
        translated_text = tokenizer.batch_decode(translated_ids, skip_special_tokens=True)[0]
    except Exception as exc:
        logger.exception("Translation inference failed")
        raise HTTPException(status_code=500, detail=f"Translation error: {exc}") from exc

    logger.info("Translation result (first 120 chars): %s", translated_text[:120])
    return {
        "translated_text": translated_text,
        "source_lang": source_lang,
        "target_lang": target_lang,
    }


# ---------------------------------------------------------------------------
# POST /describe-image — Image Description
# ---------------------------------------------------------------------------
@app.post("/describe-image", tags=["Image Description"])
async def describe_image(
    file: UploadFile = File(..., description="Image file (JPG, PNG, BMP, WEBP, …)"),
):
    """
    Upload an image and receive a natural-language caption generated by
    Salesforce BLIP.
    """
    logger.info("Image description request — file=%s", file.filename)

    if blip_processor is None or blip_model is None:
        raise HTTPException(status_code=503, detail="BLIP model not loaded.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not open image: {exc}"
        ) from exc

    try:
        inputs = blip_processor(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            output_ids = blip_model.generate(**inputs, max_new_tokens=100)
        caption = blip_processor.decode(output_ids[0], skip_special_tokens=True).strip()
    except Exception as exc:
        logger.exception("BLIP inference failed")
        raise HTTPException(status_code=500, detail=f"Image captioning error: {exc}") from exc

    logger.info("Image caption: %s", caption)
    return {"description": caption}


# ---------------------------------------------------------------------------
# Entry-point (for `python main.py`)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
        log_level="info",
    )
