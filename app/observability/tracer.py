from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from threading import Lock
from typing import Any

from app.core.models import ResearchResult, StepTrace
from app.core.text import estimate_tokens, short_snippet

try:
    from langfuse import get_client as get_langfuse_client
except ImportError:  # pragma: no cover - optional integration
    get_langfuse_client = None


class TraceRecorder:
    def __init__(
        self,
        path: Path,
        langfuse_enabled: bool = False,
    ) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self.langfuse_configured = langfuse_enabled
        self._langfuse = get_langfuse_client() if langfuse_enabled and get_langfuse_client else None

    def status(self) -> dict[str, Any]:
        return {
            "configured": self.langfuse_configured,
            "active": self._langfuse is not None,
            "trace_path": self.path.as_posix(),
        }

    def new_trace_id(self) -> str:
        return uuid.uuid4().hex

    def build_step(
        self,
        *,
        name: str,
        route: str,
        duration_ms: float,
        input_payload: Any,
        output_payload: Any,
        cache_hit: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> StepTrace:
        input_text = json.dumps(input_payload, ensure_ascii=True, default=str)
        output_text = json.dumps(output_payload, ensure_ascii=True, default=str)
        input_tokens = estimate_tokens(input_text)
        output_tokens = estimate_tokens(output_text)
        total_tokens = input_tokens + output_tokens
        estimated_cost = total_tokens * 0.0000005
        return StepTrace(
            name=name,
            route=route,
            duration_ms=duration_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost,
            cache_hit=cache_hit,
            input_preview=short_snippet(input_text),
            output_preview=short_snippet(output_text),
            metadata=metadata or {},
        )

    def persist(self, query: str, result: ResearchResult) -> None:
        record = {
            "timestamp": time.time(),
            "trace_id": result.trace_id,
            "query": query,
            "route": result.route,
            "reason": result.reason,
            "latency_ms": round(result.latency_ms, 2),
            "confidence": round(result.confidence, 4),
            "cache_hit": result.cache_hit,
            "workflow_backend": result.workflow_backend,
            "answer": result.answer,
            "citations": [citation.to_dict() for citation in result.citations],
            "steps": [step.to_dict() for step in result.steps],
        }
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")

        if self._langfuse is None:
            return

        try:  # pragma: no cover - optional integration
            with self._langfuse.start_as_current_observation(
                as_type="span",
                name="research-request",
            ) as span:
                span.update(input={"query": query}, output={"answer": result.answer, "route": result.route})
                for step in result.steps:
                    with self._langfuse.start_as_current_observation(
                        as_type="span",
                        name=step.name,
                    ) as child:
                        child.update(
                            input={"preview": step.input_preview},
                            output={"preview": step.output_preview},
                            metadata=step.metadata,
                        )
            self._langfuse.flush()
        except Exception:
            return
