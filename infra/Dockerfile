# PII Masking backend image.
# Build from the repo root:  docker build -f infra/Dockerfile -t pii-masking .
FROM python:3.9-slim

# System dependencies:
#   tesseract-ocr (+ libs) - OCR engine used by Presidio
#   ffmpeg                  - video frame extraction / re-encoding
# Note: dlib / cmake / g++ are no longer needed (face detection was removed).
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        libtesseract-dev \
        libleptonica-dev \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Faster English OCR model
ADD https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata /usr/local/share/tessdata/eng.traineddata

WORKDIR /app

# Install Python deps first so the layer caches across code changes
COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -r requirements.txt

# Application code
COPY backend/ /app/

EXPOSE 8000

# Run as a non-root user
RUN chown -R 4000:4000 /app && chmod -R g+w /app
USER 4000

# deploy.sh launches uvicorn
ENTRYPOINT ["bash", "deploy.sh"]
