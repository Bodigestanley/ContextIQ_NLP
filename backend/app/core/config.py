from dataclasses import dataclass
from pathlib import Path
import os
import hashlib

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env")


@dataclass
class Settings:
    application_name: str = "ContextIQ"
    version: str = "1.0.0"
    database_url: str = os.getenv(
        "CONTEXTIQ_DATABASE_URL", "sqlite:///./storage/contextiq.db"
    )
    storage_dir_value: str = os.getenv("CONTEXTIQ_STORAGE_DIR", "./storage")
    max_upload_size_mb: int = int(os.getenv("CONTEXTIQ_MAX_UPLOAD_SIZE_MB", "25"))
    nlp_max_text_chars: int = int(os.getenv("CONTEXTIQ_NLP_MAX_TEXT_CHARS", "1000000"))
    nltk_data_dir_value: str = os.getenv("CONTEXTIQ_NLTK_DATA_DIR", "./nltk_data")
    embedding_model_name: str = os.getenv(
        "CONTEXTIQ_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_model_revision: str = os.getenv(
        "CONTEXTIQ_EMBEDDING_MODEL_REVISION", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    )
    embedding_model_cache_dir_value: str = os.getenv(
        "CONTEXTIQ_EMBEDDING_MODEL_CACHE_DIR", "./model_cache"
    )
    semantic_chunk_target_tokens: int = int(os.getenv("CONTEXTIQ_CHUNK_TARGET_TOKENS", "450"))
    semantic_chunk_overlap_tokens: int = int(os.getenv("CONTEXTIQ_CHUNK_OVERLAP_TOKENS", "75"))
    semantic_min_similarity: float = float(os.getenv("CONTEXTIQ_MIN_SIMILARITY", "0.25"))
    semantic_max_document_chunks: int = int(os.getenv("CONTEXTIQ_MAX_DOCUMENT_CHUNKS", "10000"))
    semantic_embedding_batch_size: int = int(os.getenv("CONTEXTIQ_EMBEDDING_BATCH_SIZE", "32"))
    semantic_embedding_cpu_threads: int = int(os.getenv("CONTEXTIQ_EMBEDDING_CPU_THREADS", "2"))
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    ollama_timeout: float = float(os.getenv("OLLAMA_TIMEOUT", "180"))
    ollama_connect_timeout: float = float(os.getenv("OLLAMA_CONNECT_TIMEOUT", "3"))
    rag_max_output_tokens: int = int(os.getenv("RAG_MAX_OUTPUT_TOKENS", "400"))
    comparison_max_output_tokens: int = int(os.getenv("CONTEXTIQ_COMPARISON_MAX_OUTPUT_TOKENS", "700"))
    rag_max_context_chars: int = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "12000"))
    rag_assistant_context_chars: int = int(os.getenv("RAG_ASSISTANT_CONTEXT_CHARS", "8000"))
    rag_context_window_tokens: int = int(os.getenv("RAG_CONTEXT_WINDOW_TOKENS", "4096"))
    knowledge_max_nodes: int = int(os.getenv("CONTEXTIQ_KNOWLEDGE_MAX_NODES", "120"))
    knowledge_max_edges: int = int(os.getenv("CONTEXTIQ_KNOWLEDGE_MAX_EDGES", "250"))
    knowledge_max_documents: int = int(os.getenv("CONTEXTIQ_KNOWLEDGE_MAX_DOCUMENTS", "20"))
    knowledge_min_cooccurrence: int = int(os.getenv("CONTEXTIQ_KNOWLEDGE_MIN_COOCCURRENCE", "2"))
    trend_max_features: int = int(os.getenv("CONTEXTIQ_TREND_MAX_FEATURES", "3000"))
    trend_max_documents: int = int(os.getenv("CONTEXTIQ_TREND_MAX_DOCUMENTS", "20"))
    trend_default_topics: int = int(os.getenv("CONTEXTIQ_TREND_DEFAULT_TOPICS", "5"))
    trend_max_topics: int = int(os.getenv("CONTEXTIQ_TREND_MAX_TOPICS", "12"))
    trend_max_clusters: int = int(os.getenv("CONTEXTIQ_TREND_MAX_CLUSTERS", "10"))
    research_gap_max_documents: int = int(os.getenv("CONTEXTIQ_RESEARCH_GAP_MAX_DOCUMENTS", "20"))
    research_gap_max_candidates: int = int(os.getenv("CONTEXTIQ_RESEARCH_GAP_MAX_CANDIDATES", "20"))
    cors_origins_value: str = os.getenv(
        "CONTEXTIQ_CORS_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:4173,http://localhost:4173",
    )
    remote_mode: bool = os.getenv("CONTEXTIQ_REMOTE_MODE", "false").lower() == "true"
    remote_allowed_users_value: str = os.getenv("CONTEXTIQ_REMOTE_ALLOWED_USERS", "")
    remote_allowed_hosts_value: str = os.getenv("CONTEXTIQ_REMOTE_ALLOWED_HOSTS", "")
    remote_max_requests_per_minute: int = int(os.getenv("CONTEXTIQ_REMOTE_MAX_REQUESTS_PER_MINUTE", "90"))

    @property
    def storage_dir(self) -> Path:
        path = Path(self.storage_dir_value)
        return path.resolve() if path.is_absolute() else (BACKEND_DIR / path).resolve()

    @property
    def upload_dir(self) -> Path:
        return self.active_storage_dir / "uploads"

    @property
    def extracted_text_dir(self) -> Path:
        return self.active_storage_dir / "extracted_text"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def nltk_data_dir(self) -> Path:
        path = Path(self.nltk_data_dir_value)
        return path.resolve() if path.is_absolute() else (BACKEND_DIR / path).resolve()

    @property
    def embedding_model_cache_dir(self) -> Path:
        path = Path(self.embedding_model_cache_dir_value)
        return path.resolve() if path.is_absolute() else (BACKEND_DIR / path).resolve()

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins_value.split(",") if origin.strip()]

    @property
    def remote_allowed_users(self) -> set[str]:
        return {item.strip().lower() for item in self.remote_allowed_users_value.split(",") if item.strip()}

    @property
    def remote_allowed_hosts(self) -> list[str]:
        return [item.strip().lower() for item in self.remote_allowed_hosts_value.split(",") if item.strip()]

    @property
    def active_database_url(self) -> str:
        if self.remote_mode:
            return "sqlite:///./remote_demo/storage/contextiq_remote.db"
        return self.database_url

    @property
    def active_storage_dir(self) -> Path:
        if self.remote_mode:
            return (BACKEND_DIR / "remote_demo" / "storage").resolve()
        return self.storage_dir

    def owner_storage_prefix(self, owner_id: str) -> str:
        if not self.remote_mode:
            return ""
        safe_owner = hashlib.sha256(owner_id.encode("utf-8")).hexdigest()[:24]
        return f"users/{safe_owner}/"


settings = Settings()
