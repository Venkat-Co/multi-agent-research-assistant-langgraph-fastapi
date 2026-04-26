from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    app_name: str
    environment: str
    base_dir: Path
    env_path: Path
    data_dir: Path
    knowledge_dir: Path
    uploads_dir: Path
    web_corpus_path: Path
    eval_dataset_path: Path
    traces_path: Path
    default_top_k: int
    cache_ttl_seconds: int
    route_knowledge_threshold: float
    route_hybrid_threshold: float
    faithfulness_threshold: float
    relevance_threshold: float
    latency_threshold_ms: int
    web_search_provider: str
    tavily_api_key: str | None
    openai_api_key: str | None
    openai_model: str
    pinecone_api_key: str | None
    pinecone_index_name: str | None
    pinecone_namespace: str
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_base_url: str
    prefer_langgraph: bool


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    base_dir = Path(__file__).resolve().parents[2]
    env_path = base_dir / ".env"
    _load_dotenv(env_path)
    data_dir = base_dir / "data"
    logs_dir = base_dir / "logs"
    reports_dir = base_dir / "reports"
    logs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        app_name="multi-agent-research-assistant",
        environment=os.getenv("APP_ENV", "development"),
        base_dir=base_dir,
        env_path=env_path,
        data_dir=data_dir,
        knowledge_dir=data_dir / "knowledge",
        uploads_dir=data_dir / "knowledge" / "uploads",
        web_corpus_path=data_dir / "web" / "demo_web_results.json",
        eval_dataset_path=data_dir / "eval_dataset.json",
        traces_path=logs_dir / "traces.jsonl",
        default_top_k=int(os.getenv("DEFAULT_TOP_K", "3")),
        cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "600")),
        route_knowledge_threshold=float(os.getenv("ROUTE_KNOWLEDGE_THRESHOLD", "0.18")),
        route_hybrid_threshold=float(os.getenv("ROUTE_HYBRID_THRESHOLD", "0.10")),
        faithfulness_threshold=float(os.getenv("FAITHFULNESS_THRESHOLD", "0.78")),
        relevance_threshold=float(os.getenv("RELEVANCE_THRESHOLD", "0.78")),
        latency_threshold_ms=int(os.getenv("LATENCY_THRESHOLD_MS", "3000")),
        web_search_provider=os.getenv("WEB_SEARCH_PROVIDER", "static"),
        tavily_api_key=os.getenv("TAVILY_API_KEY"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        pinecone_api_key=os.getenv("PINECONE_API_KEY"),
        pinecone_index_name=os.getenv("PINECONE_INDEX_NAME"),
        pinecone_namespace=os.getenv("PINECONE_NAMESPACE", "research-assistant"),
        langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
        langfuse_base_url=os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"),
        prefer_langgraph=_env_bool("PREFER_LANGGRAPH", True),
    )
