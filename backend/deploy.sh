#!/usr/bin/env bash
# Launch the PII masking API. Workers default to 1; override with WEB_CONCURRENCY.
exec uvicorn app:app --host 0.0.0.0 --port 8000 --workers "${WEB_CONCURRENCY:-1}"