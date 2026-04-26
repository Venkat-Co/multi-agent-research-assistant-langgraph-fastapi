from __future__ import annotations

import time
from copy import deepcopy
from importlib.util import find_spec
from typing import Any, TypedDict

from app.agents.final_writer import FinalWriter
from app.agents.internet import InternetHelper
from app.agents.knowledge import KnowledgeHelper
from app.agents.router import RouterHelper
from app.core.cache import TTLCache
from app.core.models import AskRequest, DraftResult, ResearchResult, RouteDecision
from app.observability.tracer import TraceRecorder

try:
    from langgraph.graph import END, START, StateGraph
except ImportError:  # pragma: no cover - optional integration
    END = START = StateGraph = None


class WorkflowState(TypedDict, total=False):
    trace_id: str
    request: AskRequest
    route: str
    reason: str
    steps: list
    knowledge_draft: DraftResult | None
    web_draft: DraftResult | None
    final_answer: str
    citations: list
    confidence: float
    route_decision: RouteDecision


class ResearchAssistantWorkflow:
    def __init__(
        self,
        *,
        router: RouterHelper,
        knowledge_helper: KnowledgeHelper,
        internet_helper: InternetHelper,
        final_writer: FinalWriter,
        cache: TTLCache,
        tracer: TraceRecorder,
        prefer_langgraph: bool,
    ) -> None:
        self.router = router
        self.knowledge_helper = knowledge_helper
        self.internet_helper = internet_helper
        self.final_writer = final_writer
        self.cache = cache
        self.tracer = tracer
        self.workflow_backend = "builtin"
        self._graph = None

        if prefer_langgraph and StateGraph is not None:
            try:
                self._graph = self._build_langgraph()
                self.workflow_backend = "langgraph"
            except Exception:
                self._graph = None
                self.workflow_backend = "builtin"

    def ask(self, request: AskRequest) -> ResearchResult:
        cache_key = f"{request.query.lower().strip()}::{request.top_k}"
        trace_id = self.tracer.new_trace_id()
        started = time.perf_counter()

        if request.use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                cached_copy = deepcopy(cached)
                cache_step = self.tracer.build_step(
                    name="cache",
                    route=cached_copy.route,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    input_payload={"query": request.query, "top_k": request.top_k},
                    output_payload={"cache_hit": True, "answer": cached_copy.answer},
                    cache_hit=True,
                    metadata={"cached_trace_id": cached_copy.trace_id},
                )
                cached_copy.trace_id = trace_id
                cached_copy.cache_hit = True
                cached_copy.steps = [cache_step]
                cached_copy.latency_ms = (time.perf_counter() - started) * 1000
                self.tracer.persist(request.query, cached_copy)
                return cached_copy

        initial_state = {
            "trace_id": trace_id,
            "request": request,
            "route": "pending",
            "reason": "",
            "steps": [],
            "knowledge_draft": None,
            "web_draft": None,
            "final_answer": "",
            "citations": [],
            "confidence": 0.0,
        }

        if self._graph is not None:
            final_state = self._graph.invoke(initial_state)
        else:
            final_state = self._invoke_builtin(initial_state)

        result = ResearchResult(
            answer=final_state["final_answer"],
            route=final_state["route"],
            reason=final_state["reason"],
            citations=final_state["citations"],
            steps=final_state["steps"],
            trace_id=trace_id,
            latency_ms=(time.perf_counter() - started) * 1000,
            confidence=final_state["confidence"],
            cache_hit=False,
            workflow_backend=self.workflow_backend,
        )
        if request.use_cache:
            self.cache.set(cache_key, deepcopy(result))
        self.tracer.persist(request.query, result)
        return result

    def runtime_status(self, settings) -> dict[str, Any]:
        knowledge_store = self.knowledge_helper.document_store
        web_search = self.internet_helper.web_search_client
        knowledge_stats = getattr(knowledge_store, "stats", lambda: {"backend": type(knowledge_store).__name__})()
        web_stats = getattr(web_search, "stats", lambda: {"backend": type(web_search).__name__})()
        return {
            "status": "ok",
            "environment": settings.environment,
            "env_path": settings.env_path.as_posix(),
            "workflow_backend": self.workflow_backend,
            "cache_ttl_seconds": self.cache.ttl_seconds,
            "uploads_dir": settings.uploads_dir.as_posix(),
            "features": {
                "document_upload": find_spec("multipart") is not None,
            },
            "routing": {
                "knowledge_threshold": self.router.knowledge_threshold,
                "hybrid_threshold": self.router.hybrid_threshold,
            },
            "knowledge_store": knowledge_stats,
            "web_search": web_stats,
            "providers": {
                "pinecone": {
                    "configured": bool(settings.pinecone_api_key and settings.pinecone_index_name),
                    "active": knowledge_stats.get("backend") == "pinecone",
                },
                "tavily": {
                    "configured": bool(settings.tavily_api_key),
                    "active": web_stats.get("backend") == "tavily",
                },
                "langfuse": self.tracer.status(),
            },
        }

    def reindex_knowledge_base(self) -> dict[str, Any]:
        store = self.knowledge_helper.document_store
        started = time.perf_counter()
        chunk_count = store.reindex()
        upserted_chunks = None
        upsert_error = None
        if hasattr(store, "upsert"):
            try:
                upserted_chunks = store.upsert()
            except Exception as exc:  # pragma: no cover - network/provider dependent
                upsert_error = str(exc)
        duration_ms = (time.perf_counter() - started) * 1000
        store_stats = getattr(store, "stats", lambda: {"backend": type(store).__name__})()
        return {
            "status": "ok",
            "duration_ms": round(duration_ms, 2),
            "chunk_count": chunk_count,
            "upserted_chunks": upserted_chunks,
            "upsert_error": upsert_error,
            "knowledge_store": store_stats,
        }

    def _build_langgraph(self):  # pragma: no cover - optional integration
        builder = StateGraph(WorkflowState)
        builder.add_node("router", self._router_node)
        builder.add_node("knowledge", self._knowledge_node)
        builder.add_node("internet", self._internet_node)
        builder.add_node("final_writer", self._final_writer_node)
        builder.add_edge(START, "router")
        builder.add_conditional_edges(
            "router",
            self._router_transition,
            {
                "knowledge": "knowledge",
                "internet": "internet",
                "hybrid": "knowledge",
                "final_writer": "final_writer",
            },
        )
        builder.add_conditional_edges(
            "knowledge",
            self._knowledge_transition,
            {
                "internet": "internet",
                "final_writer": "final_writer",
            },
        )
        builder.add_edge("internet", "final_writer")
        builder.add_edge("final_writer", END)
        return builder.compile()

    def _invoke_builtin(self, state: dict[str, Any]) -> dict[str, Any]:
        state.update(self._router_node(state))
        next_step = self._router_transition(state)
        if next_step == "knowledge":
            state.update(self._knowledge_node(state))
            next_step = self._knowledge_transition(state)
        if next_step == "internet":
            state.update(self._internet_node(state))
        state.update(self._final_writer_node(state))
        return state

    def _router_node(self, state: dict[str, Any]) -> dict[str, Any]:
        request: AskRequest = state["request"]
        started = time.perf_counter()
        preview_hits = self.knowledge_helper.document_store.search(request.query, top_k=1)
        preview_score = preview_hits[0].score if preview_hits else 0.0
        decision: RouteDecision = self.router.route(request.query, preview_score)
        step = self.tracer.build_step(
            name="router",
            route=decision.route,
            duration_ms=(time.perf_counter() - started) * 1000,
            input_payload={"query": request.query, "knowledge_preview_score": preview_score},
            output_payload={"route": decision.route, "reason": decision.reason},
            metadata={"knowledge_preview_score": round(preview_score, 4)},
        )
        steps = [*state["steps"], step]
        return {
            "route": decision.route,
            "reason": decision.reason,
            "steps": steps,
            "route_decision": decision,
        }

    def _knowledge_node(self, state: dict[str, Any]) -> dict[str, Any]:
        request: AskRequest = state["request"]
        started = time.perf_counter()
        draft: DraftResult = self.knowledge_helper.run(request.query, request.top_k)
        step = self.tracer.build_step(
            name="knowledge_helper",
            route=state["route"],
            duration_ms=(time.perf_counter() - started) * 1000,
            input_payload={"query": request.query, "top_k": request.top_k},
            output_payload={"answer": draft.answer, "citations": [hit.uri for hit in draft.citations]},
            metadata=draft.metadata,
        )
        return {"knowledge_draft": draft, "steps": [*state["steps"], step]}

    def _internet_node(self, state: dict[str, Any]) -> dict[str, Any]:
        request: AskRequest = state["request"]
        started = time.perf_counter()
        draft: DraftResult = self.internet_helper.run(request.query, request.top_k)
        step = self.tracer.build_step(
            name="internet_helper",
            route=state["route"],
            duration_ms=(time.perf_counter() - started) * 1000,
            input_payload={"query": request.query, "top_k": request.top_k},
            output_payload={"answer": draft.answer, "citations": [hit.uri for hit in draft.citations]},
            metadata=draft.metadata,
        )
        return {"web_draft": draft, "steps": [*state["steps"], step]}

    def _final_writer_node(self, state: dict[str, Any]) -> dict[str, Any]:
        request: AskRequest = state["request"]
        drafts = [draft for draft in [state.get("knowledge_draft"), state.get("web_draft")] if draft]
        started = time.perf_counter()
        answer, citations, confidence = self.final_writer.run(request.query, state["route"], drafts)
        step = self.tracer.build_step(
            name="final_writer",
            route=state["route"],
            duration_ms=(time.perf_counter() - started) * 1000,
            input_payload={"query": request.query, "draft_count": len(drafts)},
            output_payload={"answer": answer, "citation_count": len(citations)},
            metadata={"helpers": [draft.helper for draft in drafts]},
        )
        return {
            "final_answer": answer,
            "citations": citations,
            "confidence": confidence,
            "steps": [*state["steps"], step],
        }

    def _router_transition(self, state: dict[str, Any]) -> str:
        route = state["route"]
        if route == "knowledge":
            return "knowledge"
        if route == "internet":
            return "internet"
        if route == "hybrid":
            return "knowledge"
        return "final_writer"

    def _knowledge_transition(self, state: dict[str, Any]) -> str:
        if state["route"] == "hybrid":
            return "internet"
        return "final_writer"
