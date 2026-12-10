from __future__ import annotations

import json
import hashlib
import os
import re
import tempfile
from pathlib import Path
from uuid import uuid4

import pymupdf
from fastapi import HTTPException, UploadFile, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document import Document, utc_now

PDF_MIME_TYPES = {"application/pdf", "application/octet-stream"}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_original_filename(filename: str | None) -> str:
    # Treat both POSIX and Windows separators as separators, then drop control chars.
    basename = (filename or "research-paper.pdf").replace("\\", "/").split("/")[-1]
    cleaned = re.sub(r"[\x00-\x1f\x7f]", "", basename).strip(" .")
    if not cleaned:
        cleaned = "research-paper.pdf"
    return cleaned[:255]


def safe_storage_path(relative_path: str) -> Path:
    root = settings.active_storage_dir.resolve()
    target = (root / relative_path).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid storage reference") from exc
    return target


async def store_pdf(upload: UploadFile, db: Session, title: str | None, category: str | None) -> Document:
    original_filename = clean_original_filename(upload.filename)
    if Path(original_filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Only .pdf files are accepted")
    if upload.content_type not in PDF_MIME_TYPES:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="The uploaded file must use a PDF MIME type")

    owner_id = db.info.get("contextiq_owner_id", "local")
    prefix = settings.owner_storage_prefix(owner_id)
    owner_upload_dir = settings.active_storage_dir / prefix / "uploads" if prefix else settings.upload_dir
    owner_text_dir = settings.active_storage_dir / prefix / "extracted_text" if prefix else settings.extracted_text_dir
    owner_upload_dir.mkdir(parents=True, exist_ok=True)
    owner_text_dir.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    pdf_path: Path | None = None
    text_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(prefix="upload-", suffix=".part", dir=owner_upload_dir, delete=False) as temp:
            temporary_path = Path(temp.name)
            size = 0
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > settings.max_upload_size_bytes:
                    raise HTTPException(status_code=413, detail=f"PDF exceeds the {settings.max_upload_size_mb} MB upload limit")
                temp.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="The uploaded PDF is empty")

        # No hash column or schema migration is needed: compare only stored
        # files of the same size and skip missing legacy storage safely.
        same_size = db.scalars(select(Document).where(Document.file_size == size)).all()
        if same_size:
            uploaded_hash = _file_sha256(temporary_path)
            for existing in same_size:
                try:
                    existing_path = safe_storage_path(existing.file_path)
                    if existing_path.is_file() and existing_path.stat().st_size == size and _file_sha256(existing_path) == uploaded_hash:
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail=f"An identical PDF is already stored as '{existing.title}' (document ID {existing.id}).",
                        )
                except HTTPException as exc:
                    if exc.status_code == status.HTTP_409_CONFLICT:
                        raise
                    # A legacy invalid path should not block a new upload.
                    continue
                except OSError:
                    # A missing or unreadable legacy PDF is not a duplicate.
                    continue

        try:
            pdf_bytes = temporary_path.read_bytes()
            pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            if not pdf.is_pdf or pdf.needs_pass:
                pdf.close()
                raise ValueError("Unreadable or password-protected PDF")
            pages = [{"page_number": index + 1, "text": page.get_text("text")} for index, page in enumerate(pdf)]
            page_count = pdf.page_count
            metadata = {
                key: value
                for key, value in (pdf.metadata or {}).items()
                if isinstance(value, (str, int, float, bool)) or value is None
            }
            pdf.close()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="The uploaded file is not a readable PDF") from exc

        full_text = "\n\n".join(page["text"] for page in pages)
        has_text = bool(full_text.strip())
        document_id = str(uuid4())
        stored_filename = f"{document_id}.pdf"
        pdf_relative = f"{prefix}uploads/{stored_filename}"
        text_relative = f"{prefix}extracted_text/{document_id}.json"
        pdf_path = safe_storage_path(pdf_relative)
        text_path = safe_storage_path(text_relative)
        title_value = (title or "").strip() or Path(original_filename).stem
        title_value = title_value[:500]
        category_value = (category or "").strip()[:120] or None
        payload = {
            "document_id": document_id,
            "page_count": page_count,
            "text_available": has_text,
            "message": None if has_text else "Text extraction unavailable. This PDF may contain scanned pages.",
            "pages": pages,
        }

        os.replace(temporary_path, pdf_path)
        temporary_path = None
        text_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        record = Document(
            id=document_id,
            title=title_value,
            original_filename=original_filename,
            stored_filename=stored_filename,
            file_path=pdf_relative,
            extracted_text_path=text_relative,
            file_size=size,
            file_type="application/pdf",
            page_count=page_count,
            extracted_text=full_text if has_text else None,
            abstract=metadata.get("subject") or None,
            category=category_value,
            upload_status="completed",
            processing_status="completed" if has_text else "no_text",
            metadata_json=json.dumps(metadata, ensure_ascii=False),
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        db.add(record)
        try:
            db.commit()
        except SQLAlchemyError:
            db.rollback()
            raise
        db.refresh(record)
        return record
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail="Could not save document metadata") from exc
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail="Could not process the uploaded PDF") from exc
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)
        # A failed DB write must not leave an orphaned accepted upload.
        if db.is_active and db.get(Document, locals().get("document_id", "__missing__")) is None:
            if pdf_path:
                pdf_path.unlink(missing_ok=True)
            if text_path:
                text_path.unlink(missing_ok=True)
        await upload.close()
