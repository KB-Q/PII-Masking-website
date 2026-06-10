# PII Masking

A service that redacts personally identifiable information (PII) — faces and on-screen
text such as names, addresses, phone numbers, emails, and ID numbers — from images and
(planned) video. Built on Microsoft Presidio + spaCy NER, Tesseract OCR, and dlib face
detection. CPU-only; no GPU required.

> **Status:** Being modernized from an internal frame-redaction API into a public,
> self-serve web service. See [the launch plan](#roadmap) below.

## Repository layout

| Path | Purpose |
|------|---------|
| `backend/` | FastAPI service + redaction pipeline (the live application code). |
| `backend/tests/` | Pipeline and API tests. |
| `frontend/` | Web app (Next.js) — added in a later phase. |
| `infra/` | Dockerfile, deploy scripts, and infrastructure config. |
| `docs/` | Project documentation. The API is self-documenting via FastAPI's auto-generated OpenAPI spec at `/docs` when the service runs. |
| `samples/` | A small, curated set of sample images for tests and demos. |
| `archive/` | R&D notebooks, prototypes (Pyodide), Figma designs, historical outputs, and bulky test-image sets. **Not version-controlled** (see `.gitignore`); kept on disk for reference. |

## Backend

The core entry point is `backend/app.py` (FastAPI). PII detection logic lives in
`backend/Presidio.py` and model/recognizer setup in `backend/initialize_model.py`.

### Required at runtime
- **Tesseract OCR** (system package) — see `infra/Dockerfile`.
- **dlib face-landmark model** `shape_predictor_68_face_landmarks.dat` — not committed;
  fetched at build time. Download from
  <http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2>.
- **spaCy model** `en_core_web_sm` — installed via `backend/requirements.txt`.

### Run locally
```bash
cd backend
pip install -r requirements.txt
# ensure tesseract is installed and shape_predictor_68_face_landmarks.dat is present
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Roadmap

This repo is being reorganized and modernized to launch as a paid consumer web service
(free tier with ads + pay-per-use credits) supporting both images and video. The detailed
phased plan is tracked separately. High level:

0. **Cleanup** — repo reorg, secret purge, version control *(done)*.
1. **Backend** — clean pipeline module, dead code removed, async job model
   (submit → poll → download), consumer-grade redaction styles *(done)*.
2. **Video** — frame extraction/re-stitching with ffmpeg, reusing the existing
   similar-frame grouping optimization *(done)*.
3. **Frontend** — Next.js upload UI with progress and before/after preview.
4. **Monetization** — accounts, credits (Stripe), free-tier quota + ads.
5. **Deploy & observability** — containerized worker, metrics, error tracking.

### API quick reference

- `POST /upload` — synchronous; multipart `zip_file` of images → redacted zip.
  Form fields: `style` (`black`|`blur`|`pixelate`), `region` (`generic`|`india_kyc`).
- `POST /jobs` — async; multipart `file` = a `.zip` of images **or** a video
  (`.mp4/.mov/.webm/.mkv/.avi/.m4v`). Returns `202` + `job_id`.
  - `GET /jobs/{id}` — poll status (`queued`/`processing`/`done`/`failed`).
  - `GET /jobs/{id}/result` — download redacted zip or video when `done`.
- Video guardrails (env-overridable): `MAX_VIDEO_SECONDS` (120), `MAX_VIDEO_PIXELS` (1080p).

## Security & privacy notes

- All references to the original internal deployment (private hostnames, proxy headers,
  credentials such as JWTs and presigned S3 URLs) have been **removed** from the tracked
  source. They were expired, but treat any surviving copies as compromised.
- Privacy is the product: uploads and results are intended to auto-expire, and image
  contents are never logged.
