# ============================================================
# Multi-Modal AI Microservice — Dockerfile
# ============================================================
# Uses the NVIDIA CUDA base image so torch can use the GPU
# inside the container.  Falls back to CPU automatically if
# no GPU is available at runtime.
# ============================================================

FROM nvidia/cuda:12.2.2-runtime-ubuntu22.04

# Prevent interactive prompts during apt installs
ENV DEBIAN_FRONTEND=noninteractive

# ---- System dependencies ----
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-dev \
        ffmpeg \
        git \
    && rm -rf /var/lib/apt/lists/*

# Symlink python -> python3
RUN ln -sf /usr/bin/python3 /usr/bin/python

WORKDIR /app

# ---- Python dependencies ----
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ---- Application code ----
COPY main.py .

# ---- Pre-download models (optional — makes first boot faster) ----
# Uncomment the lines below to bake models into the image.
# This increases image size but eliminates download time at startup.
#
# RUN python -c "\
# from transformers import WhisperProcessor, WhisperForConditionalGeneration; \
# WhisperProcessor.from_pretrained('openai/whisper-small'); \
# WhisperForConditionalGeneration.from_pretrained('openai/whisper-small'); \
# from transformers import BlipProcessor, BlipForConditionalGeneration; \
# BlipProcessor.from_pretrained('Salesforce/blip-image-captioning-base'); \
# BlipForConditionalGeneration.from_pretrained('Salesforce/blip-image-captioning-base'); \
# from transformers import MarianTokenizer, MarianMTModel; \
# MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-en-fr'); \
# MarianMTModel.from_pretrained('Helsinki-NLP/opus-mt-en-fr'); \
# "

# ---- Runtime ----
EXPOSE 8000

# Use 4 workers for production; adjust as needed
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
