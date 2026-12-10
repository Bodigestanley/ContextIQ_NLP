"""Safely import the bundled research corpus into the isolated remote demo account.

Run from the project root with backend/.venv/Scripts/python.exe. The script
uses the allowlisted private Tailscale HTTPS origin and the existing ContextIQ
upload, NLP, and semantic-index APIs. It never calls Ollama and never targets
the local research database.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf
import httpx
from sqlalchemy import func, select

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.core.config import BACKEND_DIR, settings  # noqa: E402
from app.database.session import SessionLocal, engine  # noqa: E402
from app.models.document import Document  # noqa: E402
from app.models.nlp_analysis import NLPAnalysis  # noqa: E402
from app.models.semantic import SemanticChunk, SemanticIndexJob  # noqa: E402
from app.services.nlp.metadata_extraction import extract_metadata  # noqa: E402

CORPUS = ROOT / "research_test_corpus"
REMOTE_DB = (BACKEND_DIR / "remote_demo" / "storage" / "contextiq_remote.db").resolve()
LOCAL_DB = (BACKEND_DIR / "storage" / "contextiq.db").resolve()
CATEGORY_NAMES = {
    "01_AI_Machine_Learning": "AI/ML",
    "02_Cybersecurity": "Cybersecurity",
    "03_Cloud_DevOps": "Cloud/DevOps",
    "04_IoT": "IoT",
    "05_Blockchain": "Blockchain",
}
TERMINAL_INDEX_STATES = {"indexed", "failed", "completed", "completed_with_warnings"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_hash_from_storage(relative: str) -> str | None:
    candidate = (settings.active_storage_dir / relative).resolve()
    try:
        candidate.relative_to(settings.active_storage_dir.resolve())
    except ValueError:
        return None
    return sha256(candidate) if candidate.is_file() else None


def read_pdf(path: Path, category: str) -> tuple[int, int, dict[str, Any], str]:
    with pymupdf.open(path) as pdf:
        if not pdf.is_pdf or pdf.needs_pass or not pdf.page_count:
            raise ValueError(f"Unreadable or protected PDF: {path.name}")
        page_count = pdf.page_count
        page_text = pdf[0].get_text("text")
        metadata = {
            key: value for key, value in (pdf.metadata or {}).items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        title_data = extract_metadata(
            title="", filename=path.name, metadata=metadata,
            pages=[{"page_number": 1, "text": page_text}], category=category,
        )
        return page_count, sum(len(page.get_text("text")) for page in pdf), metadata, title_data["title"]


def make_session() -> httpx.Client:
    return httpx.Client(headers={"Accept": "application/json"}, follow_redirects=True)


def request_json(session: httpx.Client, method: str, url: str, **kwargs: Any) -> Any:
    response = session.request(method, url, timeout=kwargs.pop("timeout", 120), **kwargs)
    if response.status_code >= 400:
        detail = ""
        try:
            detail = str(response.json().get("detail", ""))[:300]
        except Exception:
            pass
        raise RuntimeError(f"API {method} {response.request.url.path} returned HTTP {response.status_code}: {detail or 'request failed'}")
    if response.status_code == 204 or not response.content:
        return None
    return response.json()


def verify_remote_target(session: httpx.Client, base_url: str) -> tuple[list[dict[str, Any]], str]:
    if not settings.remote_mode:
        raise RuntimeError("Remote mode is disabled; refusing to import.")
    active_db = Path(engine.url.database or "").resolve()
    if active_db != REMOTE_DB or active_db == LOCAL_DB:
        raise RuntimeError("Active database is not the isolated remote demo database; refusing to import.")
    if not REMOTE_DB.is_file():
        raise RuntimeError("Remote database file is missing; refusing to create or initialize a new database.")
    if not LOCAL_DB.is_file() or sha256(LOCAL_DB) != EXPECTED_ORIGINAL_HASH:
        raise RuntimeError("The original local database fingerprint does not match the protected baseline; refusing to import.")
    if not settings.remote_allowed_users or len(settings.remote_allowed_users) != 1:
        raise RuntimeError("Expected exactly one explicitly authorized remote account; refusing to import.")
    if not settings.remote_allowed_hosts:
        raise RuntimeError("No exact private HTTPS host is configured.")

    with SessionLocal() as db:
        rows = db.scalars(select(Document)).all()
        owner_ids = {row.owner_id for row in rows}
        if owner_ids != settings.remote_allowed_users:
            raise RuntimeError("Remote document ownership does not match the configured authorized account.")
        local = {
            row.id: (row.title, row.original_filename, row.page_count, row.file_size, row.processing_status)
            for row in rows
        }
        local_ids = set(local)
        local_fingerprint = sha256(REMOTE_DB)

    api_payload = request_json(session, "GET", f"{base_url}/api/documents?offset=0&limit=100")
    api_items = api_payload.get("items", [])
    remote = {
        str(row.get("id")): (
            row.get("title"), row.get("original_filename"), row.get("page_count"),
            row.get("file_size"), row.get("processing_status"),
        )
        for row in api_items
    }
    if local_ids != set(remote) or any(remote.get(key) != value for key, value in local.items()):
        raise RuntimeError("The private API records do not exactly match the isolated remote database; refusing to write to an unverified target.")
    if api_payload.get("total") != len(local):
        raise RuntimeError("Remote API count and remote database count disagree.")
    return api_items, local_fingerprint


def backup_remote_database(expected_hash: str) -> Path:
    backup_dir = BACKEND / "remote_demo" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = backup_dir / f"contextiq_remote_pre_corpus_import_{stamp}.db"
    with sqlite3.connect(REMOTE_DB) as source, sqlite3.connect(backup_path) as target:
        source.backup(target)
    with sqlite3.connect(f"file:{backup_path.as_posix()}?mode=ro", uri=True) as check:
        integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
    if integrity != "ok" or sha256(REMOTE_DB) != expected_hash:
        backup_path.unlink(missing_ok=True)
        raise RuntimeError("Remote backup verification failed or the database changed during backup.")
    return backup_path


def prepare_pdf(path: Path) -> dict[str, Any]:
    if path.stat().st_size > settings.max_upload_size_bytes:
        raise ValueError(f"PDF exceeds the configured upload limit: {path.name}")
    category = CATEGORY_NAMES.get(path.parent.name)
    if not category:
        raise ValueError(f"Unrecognized research category directory: {path.parent.name}")
    pages, text_length, metadata, title = read_pdf(path, category)
    if text_length < 300:
        raise ValueError(f"Insufficient selectable text for NLP: {path.name}")
    return {
        "path": path, "category": category, "page_count": pages,
        "text_length": text_length, "pdf_metadata": metadata,
        "title": title[:500], "sha256": sha256(path), "size": path.stat().st_size,
    }


def current_owner_hashes() -> dict[str, tuple[str, str]]:
    result: dict[str, tuple[str, str]] = {}
    with SessionLocal() as db:
        for row in db.scalars(select(Document)).all():
            digest = file_hash_from_storage(row.file_path)
            if digest:
                result[digest] = (row.id, row.original_filename)
    return result


def sync_document_metadata(document_id: str, category: str, analysis: dict[str, Any]) -> None:
    extracted = dict(analysis.get("metadata") or {})
    title = extracted.get("title")
    if not isinstance(title, str) or not title.strip() or extracted.get("title_source") == "filename_fallback":
        title = None
    with SessionLocal.begin() as db:
        row = db.get(Document, document_id)
        if row is None:
            raise RuntimeError("Imported document is absent from the isolated remote database.")
        row.category = category
        if title:
            row.title = title[:500]
        extracted["category"] = category
        extracted["category_source"] = "research_corpus_parent_folder"
        metadata = row.metadata_dict
        metadata["contextiq_academic_metadata"] = extracted
        metadata["contextiq_category_source"] = "research_corpus_parent_folder"
        metadata["contextiq_title_source"] = extracted.get("title_source", "unavailable")
        row.metadata_json = json.dumps(metadata, ensure_ascii=False)


def ensure_nlp(session: httpx.Client, base_url: str, document_id: str) -> dict[str, Any]:
    path = f"{base_url}/api/nlp/documents/{document_id}/analysis"
    try:
        analysis = request_json(session, "GET", path)
    except RuntimeError as error:
        if "HTTP 404" not in str(error):
            raise
        analysis = None
    if not analysis or analysis.get("processing_version") != "nlp-v2" or analysis.get("status") not in {"completed", "completed_with_warnings"}:
        analysis = request_json(session, "POST", f"{base_url}/api/nlp/documents/{document_id}/analyze?max_keywords=30", timeout=300)
    if analysis.get("status") not in {"completed", "completed_with_warnings"}:
        raise RuntimeError("NLP analysis did not complete successfully.")
    return analysis


def ensure_index(session: httpx.Client, base_url: str, document_id: str) -> dict[str, Any]:
    status_url = f"{base_url}/api/semantic/documents/{document_id}/index"
    state = request_json(session, "GET", status_url)
    if state.get("is_current") and state.get("status") == "indexed":
        return state
    request_json(session, "POST", f"{base_url}/api/semantic/index/{document_id}", timeout=30)
    deadline = time.monotonic() + 1800
    delay = 2
    while time.monotonic() < deadline:
        state = request_json(session, "GET", status_url, timeout=60)
        if state.get("status") in TERMINAL_INDEX_STATES:
            if state.get("status") != "indexed" or not state.get("is_current"):
                raise RuntimeError(f"Semantic indexing ended in state {state.get('status')!r}.")
            return state
        time.sleep(delay)
        delay = min(15, delay * 1.5)
    raise TimeoutError("Semantic indexing exceeded 30 minutes.")


def counts(document_ids: set[str]) -> dict[str, int]:
    with SessionLocal() as db:
        return {
            "documents": db.scalar(select(func.count()).select_from(Document)) or 0,
            "nlp_records_for_corpus": db.scalar(select(func.count()).select_from(NLPAnalysis).where(NLPAnalysis.document_id.in_(document_ids))) or 0,
            "current_nlp_v2_for_corpus": db.scalar(select(func.count()).select_from(NLPAnalysis).where(NLPAnalysis.document_id.in_(document_ids), NLPAnalysis.processing_version == "nlp-v2", NLPAnalysis.status.in_(["completed", "completed_with_warnings"]))) or 0,
            "indexed_documents_for_corpus": db.scalar(select(func.count()).select_from(SemanticIndexJob).where(SemanticIndexJob.document_id.in_(document_ids), SemanticIndexJob.status == "indexed")) or 0,
            "semantic_chunks_for_corpus": db.scalar(select(func.count()).select_from(SemanticChunk).where(SemanticChunk.document_id.in_(document_ids), SemanticChunk.embedding_status == "indexed")) or 0,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Import the local ten-paper corpus into the authorized remote ContextIQ workspace.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", dest="execute", action="store_true", help="Perform the import.")
    mode.add_argument("--dry-run", dest="execute", action="store_false", help="Explicitly run a read-only check (the default).")
    parser.set_defaults(execute=False)
    args = parser.parse_args()
    started = time.perf_counter()
    papers = [prepare_pdf(path) for path in sorted(CORPUS.rglob("*.pdf"))]
    if len(papers) != 10:
        raise RuntimeError(f"Expected exactly 10 corpus PDFs; found {len(papers)}.")
    if len({item["sha256"] for item in papers}) != 10:
        raise RuntimeError("The corpus contains duplicate file hashes; resolve duplicates before import.")

    session = make_session()
    host = settings.remote_allowed_hosts[0] if settings.remote_allowed_hosts else ""
    base_url = f"https://{host}"
    session.headers["Origin"] = base_url
    api_items, before_hash = verify_remote_target(session, base_url)
    existing_hashes = current_owner_hashes()
    dry_rows = []
    for item in papers:
        duplicate = existing_hashes.get(item["sha256"])
        dry_rows.append({
            "filename": item["path"].name, "category": item["category"],
            "title": item["title"], "pages": item["page_count"],
            "text_characters": item["text_length"], "duplicate": bool(duplicate),
            "existing_document_id": duplicate[0] if duplicate else None,
        })
    print(json.dumps({"mode": "execute" if args.execute else "dry_run", "discovered_pdfs": len(papers), "pre_import_remote_documents": len(api_items), "remote_database_sha256_before": before_hash, "documents": dry_rows}, ensure_ascii=False, indent=2))
    if not args.execute:
        print("Dry run only; no database, file, or API writes were performed.")
        return 0

    backup_path = backup_remote_database(before_hash)
    print(f"Verified remote pre-import backup: {backup_path.relative_to(ROOT)} (sha256 {sha256(backup_path)})")
    owner_hashes = current_owner_hashes()
    results = []
    for number, item in enumerate(papers, 1):
        document_id = owner_hashes.get(item["sha256"], (None, ""))[0]
        operation_started = time.perf_counter()
        if document_id:
            action = "reused_existing_duplicate"
            doc = next((row for row in api_items if row.get("id") == document_id), None)
            if doc is None:
                raise RuntimeError("Duplicate hash exists in the database but not in the authorized API listing.")
        else:
            upload_deadline = time.monotonic() + 7200
            rate_limit_waits = 0
            while True:
                try:
                    with item["path"].open("rb") as pdf_file:
                        doc = request_json(
                            session, "POST", f"{base_url}/api/documents/upload", timeout=300,
                            files={"file": (item["path"].name, pdf_file, "application/pdf")},
                            data={"title": item["title"], "category": item["category"]},
                        )
                    break
                except RuntimeError as error:
                    if "HTTP 429" not in str(error) or "Upload limit reached" not in str(error):
                        raise
                    if time.monotonic() >= upload_deadline:
                        raise TimeoutError("The configured upload limit remained active for two hours; rerun the idempotent import after the window clears.") from error
                    rate_limit_waits += 1
                    if rate_limit_waits == 1 or rate_limit_waits % 5 == 0:
                        print(f"Upload rate limit is active; waiting 60 seconds before retry {rate_limit_waits}.", flush=True)
                    time.sleep(60)
            document_id = str(doc["id"])
            action = "uploaded"
            owner_hashes[item["sha256"]] = (document_id, item["path"].name)

        analysis = ensure_nlp(session, base_url, document_id)
        sync_document_metadata(document_id, item["category"], analysis)
        index = ensure_index(session, base_url, document_id)
        results.append({
            "document_id": document_id, "filename": item["path"].name,
            "title": (analysis.get("metadata") or {}).get("title") or doc.get("title"),
            "title_source": (analysis.get("metadata") or {}).get("title_source"),
            "authors": (analysis.get("metadata") or {}).get("authors"),
            "authors_source": (analysis.get("metadata") or {}).get("authors_source"),
            "publication_year": (analysis.get("metadata") or {}).get("publication_year"),
            "publication_year_source": (analysis.get("metadata") or {}).get("publication_year_source"),
            "category": item["category"], "page_count": item["page_count"],
            "text_characters": item["text_length"], "nlp_status": analysis.get("status"),
            "semantic_index_status": index.get("status"), "semantic_chunk_count": index.get("chunk_count", 0),
            "action": action, "elapsed_seconds": round(time.perf_counter() - operation_started, 2),
        })
        print(f"[{number}/10] {item['path'].name}: {action}; NLP={analysis.get('status')}; index={index.get('status')}; chunks={index.get('chunk_count', 0)}; {results[-1]['elapsed_seconds']:.1f}s")

    final_payload = request_json(session, "GET", f"{base_url}/api/documents?offset=0&limit=100")
    final_items = final_payload.get("items", [])
    if final_payload.get("total") != 10 or len(final_items) != 10:
        raise RuntimeError(f"Expected exactly 10 remote documents after import; API reports {final_payload.get('total')}.")
    final_by_hash = current_owner_hashes()
    expected_hashes = {item["sha256"] for item in papers}
    if not expected_hashes.issubset(final_by_hash):
        raise RuntimeError("One or more source PDFs are missing from remote owner storage after import.")
    corpus_ids = {final_by_hash[item["sha256"]][0] for item in papers}
    final_counts = counts(corpus_ids)
    if final_counts["current_nlp_v2_for_corpus"] != 10 or final_counts["indexed_documents_for_corpus"] != 10:
        raise RuntimeError("Post-import NLP or semantic index count is incomplete.")
    original_hash_after = sha256(LOCAL_DB) if LOCAL_DB.is_file() else None
    if original_hash_after != EXPECTED_ORIGINAL_HASH:
        raise RuntimeError("The original local database fingerprint changed during remote import.")
    if sha256(REMOTE_DB) == before_hash:
        raise RuntimeError("Remote database fingerprint did not change after successful imports.")

    print(json.dumps({
        "result": "completed", "remote_documents": len(final_items),
        "counts": final_counts, "original_local_database_sha256_unchanged": True,
        "remote_database_sha256_after": sha256(REMOTE_DB),
        "remote_backup_sha256": sha256(backup_path),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "note": "Upload requests remained within the private backend's existing hourly quota.",
        "document_results": results,
    }, ensure_ascii=False, indent=2))
    return 0


EXPECTED_ORIGINAL_HASH = "9a372c93b3331802058dc06e464b4575a1e9e765ab3348acd5641e7aa125db6c"


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Import stopped safely: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
