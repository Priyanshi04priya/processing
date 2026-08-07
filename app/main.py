"""
FastAPI entrypoint — two REST endpoints.

  POST /jobs          → upload docs + question, returns job_id
  GET  /jobs/{job_id} → poll status / fetch dual-persona JSON result

By default jobs run in a local background thread (easiest on Windows).
Set SYNC_JOBS=false in .env to use Celery + Redis instead.
"""

from __future__ import annotations

import logging
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.document_loader import SUPPORTED_EXTENSIONS
from app.models import JobStatusResponse, JobSubmitResponse

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Document Query Engine",
    description=(
        "RAG pipeline over PDF / DOCX / EML with domain auto-detection, "
        "Qdrant retrieval, CrossEncoder re-ranking, and dual-persona answers."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store for local/thread jobs (and status while running)
_local_jobs: dict[str, dict[str, Any]] = {}
_local_lock = threading.Lock()


def _safe_filename(name: str) -> str:
    """Keep the extension; strip path separators and odd characters for Windows safety."""
    base = name.replace("\\", "/").split("/")[-1]
    stem = Path(base).stem
    ext = Path(base).suffix.lower()
    stem = re.sub(r"[^\w.\- ]+", "_", stem).strip() or "upload"
    return f"{stem}{ext}"


def _set_local(job_id: str, payload: dict[str, Any]) -> None:
    with _local_lock:
        _local_jobs[job_id] = payload


def _get_local(job_id: str) -> dict[str, Any] | None:
    with _local_lock:
        return _local_jobs.get(job_id)


def _run_local_job(job_id: str, question: str, file_paths: list[str]) -> None:
    """Background thread target — runs the full RAG pipeline."""
    from app.tasks import execute_query_job

    _set_local(job_id, {"job_id": job_id, "status": "running", "question": question})
    result = execute_query_job(job_id=job_id, question=question, file_paths=file_paths)
    _set_local(job_id, result)


def _enqueue_celery(job_id: str, question: str, file_paths: list[str]) -> None:
    from app.tasks import run_query_job

    run_query_job.apply_async(
        kwargs={
            "job_id": job_id,
            "question": question,
            "file_paths": file_paths,
        },
        task_id=job_id,
    )


@app.on_event("startup")
def _ensure_upload_dir() -> None:
    settings.upload_path.mkdir(parents=True, exist_ok=True)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "upload_dir": str(settings.upload_path),
        "sync_jobs": settings.sync_jobs,
    }


@app.post("/jobs", response_model=JobSubmitResponse)
async def submit_job(
    question: str = Form(..., description="Your question about the documents"),
    files: list[UploadFile] = File(..., description="PDF, DOCX, or EML files"),
) -> JobSubmitResponse:
    """Accept documents + a question, save files, and start processing."""
    if not question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required.")

    job_id = str(uuid.uuid4())
    job_dir = settings.upload_path / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[str] = []
    for upload in files:
        name = _safe_filename(upload.filename or "upload.bin")
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        dest = (job_dir / name).resolve()
        with dest.open("wb") as out:
            shutil.copyfileobj(upload.file, out)
        saved_paths.append(str(dest))

    q = question.strip()

    # Local thread mode (default) — no Redis/Celery required
    if settings.sync_jobs:
        _set_local(job_id, {"job_id": job_id, "status": "queued", "question": q})
        thread = threading.Thread(
            target=_run_local_job,
            args=(job_id, q, saved_paths),
            daemon=True,
            name=f"job-{job_id[:8]}",
        )
        thread.start()
        return JobSubmitResponse(
            job_id=job_id,
            status="queued",
            message="Job accepted (local background thread).",
        )

    # Celery + Redis mode
    try:
        _enqueue_celery(job_id, q, saved_paths)
    except Exception as exc:
        logger.warning("Celery enqueue failed (%s); falling back to local thread", exc)
        _set_local(job_id, {"job_id": job_id, "status": "queued", "question": q})
        threading.Thread(
            target=_run_local_job,
            args=(job_id, q, saved_paths),
            daemon=True,
            name=f"job-{job_id[:8]}",
        ).start()
        return JobSubmitResponse(
            job_id=job_id,
            status="queued",
            message="Celery unavailable — ran with local background thread instead.",
        )

    return JobSubmitResponse(job_id=job_id, status="queued")


@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str) -> JobStatusResponse:
    """Poll job status (local store first, then Celery)."""
    local = _get_local(job_id)
    if local is not None:
        status = local.get("status", "pending")
        if status in {"queued", "running", "pending"}:
            return JobStatusResponse(job_id=job_id, status=status)
        return JobStatusResponse(job_id=job_id, status=status, result=local)

    # Celery lookup (only needed when SYNC_JOBS=false)
    try:
        from celery.result import AsyncResult
        from app.tasks import run_query_job

        result = AsyncResult(job_id, app=run_query_job.app)
    except Exception as exc:
        return JobStatusResponse(
            job_id=job_id,
            status="failed",
            result={"job_id": job_id, "status": "failed", "error": str(exc)},
        )

    if result.state == "PENDING":
        return JobStatusResponse(job_id=job_id, status="pending")
    if result.state in {"STARTED", "RETRY"}:
        return JobStatusResponse(job_id=job_id, status="running")
    if result.state == "FAILURE":
        return JobStatusResponse(
            job_id=job_id,
            status="failed",
            result={"job_id": job_id, "status": "failed", "error": str(result.result)},
        )
    if result.state == "SUCCESS":
        payload = result.result or {}
        return JobStatusResponse(
            job_id=job_id,
            status=payload.get("status", "completed"),
            result=payload,
        )
    return JobStatusResponse(job_id=job_id, status=str(result.state).lower())
