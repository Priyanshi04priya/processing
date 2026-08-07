"""
FastAPI entrypoint — two REST endpoints behind a Celery + Redis queue.

  POST /jobs          → upload docs + question, returns job_id
  GET  /jobs/{job_id} → poll status / fetch dual-persona JSON result
"""

from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path

from celery.result import AsyncResult
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.document_loader import SUPPORTED_EXTENSIONS
from app.models import JobStatusResponse, JobSubmitResponse
from app.tasks import run_query_job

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


def _safe_filename(name: str) -> str:
    """Keep the extension; strip path separators and odd characters for Windows safety."""
    # Normalize Windows/Unix separators before taking the basename
    base = name.replace("\\", "/").split("/")[-1]
    stem = Path(base).stem
    ext = Path(base).suffix.lower()
    stem = re.sub(r"[^\w.\- ]+", "_", stem).strip() or "upload"
    return f"{stem}{ext}"


@app.on_event("startup")
def _ensure_upload_dir() -> None:
    settings.upload_path.mkdir(parents=True, exist_ok=True)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "upload_dir": str(settings.upload_path)}


@app.post("/jobs", response_model=JobSubmitResponse)
async def submit_job(
    question: str = Form(..., description="Your question about the documents"),
    files: list[UploadFile] = File(..., description="PDF, DOCX, or EML files"),
) -> JobSubmitResponse:
    """
    Accept documents + a question, save files to disk, and enqueue a Celery job.
    """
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
        # Absolute path so Celery workers find the file even if CWD differs (common on Windows)
        saved_paths.append(str(dest))

    # Offload to Celery + Redis — use job_id as Celery task_id for easy polling
    run_query_job.apply_async(
        kwargs={
            "job_id": job_id,
            "question": question.strip(),
            "file_paths": saved_paths,
        },
        task_id=job_id,
    )

    return JobSubmitResponse(job_id=job_id, status="queued")


@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str) -> JobStatusResponse:
    """Poll Celery for job status and return the structured result when ready."""
    # task_id was set to job_id in submit_job, so lookup is direct
    result = AsyncResult(job_id, app=run_query_job.app)

    if result.state == "PENDING":
        return JobStatusResponse(job_id=job_id, status="pending")

    if result.state in {"STARTED", "RETRY"}:
        return JobStatusResponse(job_id=job_id, status="running")

    if result.state == "FAILURE":
        return JobStatusResponse(
            job_id=job_id,
            status="failed",
            result={
                "job_id": job_id,
                "status": "failed",
                "error": str(result.result),
            },
        )

    if result.state == "SUCCESS":
        payload = result.result or {}
        return JobStatusResponse(
            job_id=job_id,
            status=payload.get("status", "completed"),
            result=payload,
        )

    return JobStatusResponse(job_id=job_id, status=str(result.state).lower())
