from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.agents.final_writer import FinalWriter
from app.agents.graph import ResearchAssistantWorkflow
from app.agents.internet import InternetHelper
from app.agents.knowledge import KnowledgeHelper
from app.agents.router import RouterHelper
from app.api.routes import build_router, upload_support_enabled
from app.core.cache import TTLCache
from app.core.config import Settings, get_settings
from app.observability.tracer import TraceRecorder
from app.retrieval.document_store import LocalDocumentStore, PineconeDocumentStore
from app.retrieval.web_search import StaticWebSearchClient, TavilyWebSearchClient


def build_document_store(settings: Settings):
    if settings.pinecone_api_key and settings.pinecone_index_name:
        try:
            store = PineconeDocumentStore(
                knowledge_dir=settings.knowledge_dir,
                api_key=settings.pinecone_api_key,
                index_name=settings.pinecone_index_name,
                namespace=settings.pinecone_namespace,
            )
            store.reindex()
            store.upsert()
            return store
        except Exception:
            pass
    store = LocalDocumentStore(settings.knowledge_dir)
    store.reindex()
    return store


def build_web_client(settings: Settings):
    fallback_client = StaticWebSearchClient(settings.web_corpus_path)
    if settings.web_search_provider == "tavily" and settings.tavily_api_key:
        try:
            return TavilyWebSearchClient(settings.tavily_api_key, fallback_client=fallback_client)
        except Exception:
            pass
    return fallback_client


def build_workflow(settings: Settings | None = None) -> ResearchAssistantWorkflow:
    settings = settings or get_settings()
    tracer = TraceRecorder(
        path=settings.traces_path,
        langfuse_enabled=bool(settings.langfuse_public_key and settings.langfuse_secret_key),
    )
    router = RouterHelper(
        knowledge_threshold=settings.route_knowledge_threshold,
        hybrid_threshold=settings.route_hybrid_threshold,
    )
    knowledge_helper = KnowledgeHelper(build_document_store(settings))
    internet_helper = InternetHelper(build_web_client(settings))
    return ResearchAssistantWorkflow(
        router=router,
        knowledge_helper=knowledge_helper,
        internet_helper=internet_helper,
        final_writer=FinalWriter(),
        cache=TTLCache(settings.cache_ttl_seconds),
        tracer=tracer,
        prefer_langgraph=settings.prefer_langgraph,
    )


settings = get_settings()
workflow = build_workflow(settings)
app = FastAPI(title="Multi-Agent Research Assistant", version="0.1.0")
app.mount("/ui", StaticFiles(directory=settings.base_dir / "app" / "ui"), name="ui")
app.include_router(build_router(workflow, settings))
app.state.upload_enabled = upload_support_enabled()
