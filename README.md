# 🎙️ Multi-Modal AI Microservice

A **free, self-hosted** FastAPI microservice providing:

| Endpoint | Model | Capability |
|---|---|---|
| `POST /stt` | OpenAI Whisper (small) | Speech → Text |
| `POST /translate` | Helsinki-NLP Opus-MT | Text Translation |
| `POST /describe-image` | Salesforce BLIP | Image → Caption |

All inference happens **locally** — no external API calls, no fees.

---

## 📦 Installation

### Prerequisites
- **Python 3.10+**
- **ffmpeg** (required by `pydub` for audio conversion)
  - macOS: `brew install ffmpeg`
  - Ubuntu: `sudo apt install ffmpeg`
  - Windows: Download from https://ffmpeg.org/download.html and add to PATH

### Install dependencies

```bash
cd speechToText_MS
pip install -r requirements.txt
```

> **Note:** On first launch the Hugging Face models will be downloaded automatically (~2–3 GB total). Subsequent starts use the cache.

---

## 🚀 Running the Server

```bash
# Option 1 — via Python
python main.py

# Option 2 — via uvicorn directly
uvicorn main:app --host 0.0.0.0 --port 8000
```

The server starts at **http://localhost:8000**.  
Interactive API docs are at **http://localhost:8000/docs**.

---

## 🧪 Usage Examples

### 1. Speech-to-Text

```bash
# Basic (auto-detect language)
curl -X POST http://localhost:8000/stt \
  -F "file=@sample.mp3"

# Specify language
curl -X POST http://localhost:8000/stt \
  -F "file=@sample.wav" \
  -F "language=ar"
```

**Response:**
```json
{
  "text": "Hello, how are you?",
  "language": "auto-detected"
}
```

### 2. Translation

```bash
# English → French (default)
curl -X POST http://localhost:8000/translate \
  -F "text=Hello, how are you?"

# English → Spanish
curl -X POST http://localhost:8000/translate \
  -F "text=Hello, how are you?" \
  -F "source_lang=en" \
  -F "target_lang=es"

# Arabic → English
curl -X POST http://localhost:8000/translate \
  -F "text=مرحبا كيف حالك" \
  -F "source_lang=ar" \
  -F "target_lang=en"
```

**Response:**
```json
{
  "translated_text": "Bonjour, comment allez-vous?",
  "source_lang": "en",
  "target_lang": "fr"
}
```

### 3. Image Description

```bash
curl -X POST http://localhost:8000/describe-image \
  -F "file=@photo.jpg"
```

**Response:**
```json
{
  "description": "a dog sitting on a grassy field with a blue sky"
}
```

---

## 🐳 Docker

### Build

```bash
docker build -t ai-microservice .
```

### Run (CPU)

```bash
docker run -p 8000:8000 ai-microservice
```

### Run (GPU — requires NVIDIA Container Toolkit)

```bash
docker run --gpus all -p 8000:8000 ai-microservice
```

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL` | `openai/whisper-small` | Whisper model ID. Use `openai/whisper-tiny` for speed. |
| `BLIP_MODEL` | `Salesforce/blip-image-captioning-base` | BLIP model ID. |
| `DEFAULT_SRC_LANG` | `en` | Default source language for translation. |
| `DEFAULT_TGT_LANG` | `fr` | Default target language for translation. |

Example:

```bash
WHISPER_MODEL=openai/whisper-tiny python main.py
```

---

## 📂 Project Structure

```
speechToText_MS/
├── main.py              # FastAPI application
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container build file
├── .dockerignore
└── README.md
```

---

## 📝 Notes

- **First run** downloads models (~2–3 GB). Subsequent runs use the HF cache.
- Translation models are loaded **on-demand** per language pair and cached in memory.
- GPU is used automatically when available; otherwise CPU is used.
- Supported audio formats: MP3, WAV, OGG, FLAC, M4A, WMA, and more (via ffmpeg/pydub).
- Supported image formats: JPG, PNG, BMP, WEBP, TIFF.
