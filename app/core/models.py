from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    query: str = Field(min_length=3)
    top_k: int = Field(default=3, ge=1, le=8)
    use_cache: bool = True
    session_id: str | None = None


class SourceCitation(BaseModel):
    title: str
    uri: str
    source_type: str
    snippet: str
    score: float


class StepLog(BaseModel):
    name: str
    route: str
    duration_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    cache_hit: bool
    input_preview: str
    output_preview: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class AskResponse(BaseModel):
    answer: str
    route: str
    reason: str
    sources: list[SourceCitation]
    steps: list[StepLog]
    trace_id: str
    latency_ms: float
    confidence: float
    cache_hit: bool
    workflow_backend: str


class UploadResponse(BaseModel):
    status: str
    filename: str
    saved_path: str
    bytes_written: int
    reindex: dict[str, Any]


@dataclass
class SearchHit:
    id: str
    title: str
    content: str
    uri: str
    source_type: str
    score: float
    snippet: str
    published_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_citation(self) -> SourceCitation:
        return SourceCitation(
            title=self.title,
            uri=self.uri,
            source_type=self.source_type,
            snippet=self.snippet,
            score=round(self.score, 4),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RouteDecision:
    route: str
    reason: str
    knowledge_score: float
    requires_freshness: bool


@dataclass
class DraftResult:
    helper: str
    answer: str
    citations: list[SearchHit] = field(default_factory=list)
    confidence: float = 0.0
    evidence: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepTrace:
    name: str
    route: str
    duration_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    cache_hit: bool
    input_preview: str
    output_preview: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_model(self) -> StepLog:
        return StepLog(
            name=self.name,
            route=self.route,
            duration_ms=round(self.duration_ms, 2),
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.total_tokens,
            estimated_cost_usd=round(self.estimated_cost_usd, 6),
            cache_hit=self.cache_hit,
            input_preview=self.input_preview,
            output_preview=self.output_preview,
            metadata=self.metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["duration_ms"] = round(self.duration_ms, 2)
        payload["estimated_cost_usd"] = round(self.estimated_cost_usd, 6)
        return payload


@dataclass
class ResearchResult:
    answer: str
    route: str
    reason: str
    citations: list[SearchHit]
    steps: list[StepTrace]
    trace_id: str
    latency_ms: float
    confidence: float
    cache_hit: bool
    workflow_backend: str

    @property
    def evidence_texts(self) -> list[str]:
        return [citation.content for citation in self.citations]

    def to_response(self) -> AskResponse:
        return AskResponse(
            answer=self.answer,
            route=self.route,
            reason=self.reason,
            sources=[citation.to_citation() for citation in self.citations],
            steps=[step.to_model() for step in self.steps],
            trace_id=self.trace_id,
            latency_ms=round(self.latency_ms, 2),
            confidence=round(self.confidence, 4),
            cache_hit=self.cache_hit,
            workflow_backend=self.workflow_backend,
        )
