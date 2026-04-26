from __future__ import annotations

import re
from importlib.util import find_spec
from pathlib import Path

from fastapi import APIRouter
from fastapi import File
from fastapi import HTTPException
from fastapi import UploadFile
from fastapi.responses import FileResponse

from app.core.models import AskRequest, AskResponse, UploadResponse


ALLOWED_UPLOAD_SUFFIXES = {".md", ".txt", ".json", ".pdf"}


def upload_support_enabled() -> bool:
    return find_spec("multipart") is not None


def _safe_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", filename).strip(".-")
    return cleaned or "document.txt"


def _dedupe_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    counter = 1
    while True:
        next_candidate = directory / f"{stem}-{counter}{suffix}"
        if not next_candidate.exists():
            return next_candidate
        counter += 1


def build_router(workflow, settings) -> APIRouter:
    router = APIRouter()

    @router.get("/", include_in_schema=False)
    def root() -> FileResponse:
        return FileResponse(settings.base_dir / "app" / "ui" / "index.html")

    @router.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.get("/health/details")
    def health_details() -> dict:
        return workflow.runtime_status(settings)

    @router.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        return workflow.ask(request).to_response()

    @router.post("/admin/reindex")
    def reindex() -> dict:
        return workflow.reindex_knowledge_base()

    if upload_support_enabled():
        @router.post("/admin/upload", response_model=UploadResponse)
        async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
            original_name = file.filename or "document.txt"
            suffix = Path(original_name).suffix.lower()
            if suffix not in ALLOWED_UPLOAD_SUFFIXES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_UPLOAD_SUFFIXES))}",
                )

            settings.uploads_dir.mkdir(parents=True, exist_ok=True)
            safe_name = _safe_filename(original_name)
            destination = _dedupe_path(settings.uploads_dir, safe_name)
            payload = await file.read()
            destination.write_bytes(payload)
            reindex_payload = workflow.reindex_knowledge_base()
            return UploadResponse(
                status="ok",
                filename=destination.name,
                saved_path=destination.as_posix(),
                bytes_written=len(payload),
                reindex=reindex_payload,
            )

    return router
