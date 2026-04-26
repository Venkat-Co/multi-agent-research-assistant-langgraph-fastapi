from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from app.core.models import SearchHit
from app.core.text import lexical_score, short_snippet
from app.retrieval.embeddings import EMBEDDING_DIMENSION, cosine_similarity, hashed_embedding

try:
    from pinecone import Pinecone
except ImportError:  # pragma: no cover - optional integration
    Pinecone = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - optional integration
    PdfReader = None


@dataclass
class ChunkRecord:
    id: str
    title: str
    content: str
    uri: str
    source_type: str
    metadata: dict
    embedding: list[float]


def _index_dimension(description) -> int:
    if isinstance(description, dict):
        dimension = description.get("dimension")
        if isinstance(dimension, (int, float)):
            return int(dimension)
        embed = description.get("embed", {})
        embed_dimension = embed.get("dimension")
        if isinstance(embed_dimension, (int, float)):
            return int(embed_dimension)
        return EMBEDDING_DIMENSION

    dimension = getattr(description, "dimension", None)
    if isinstance(dimension, (int, float)):
        return int(dimension)

    embed = getattr(description, "embed", None)
    if isinstance(embed, dict):
        embed_dimension = embed.get("dimension")
        if isinstance(embed_dimension, (int, float)):
            return int(embed_dimension)
    else:
        embed_dimension = getattr(embed, "dimension", None)
        if isinstance(embed_dimension, (int, float)):
            return int(embed_dimension)

    return EMBEDDING_DIMENSION


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    if len(text) <= chunk_size:
        return [text.strip()]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(0, end - overlap)
    return [chunk for chunk in chunks if chunk]


def _read_path(path: Path) -> str:
    if path.suffix.lower() in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return "\n".join(f"{key}: {value}" for key, value in payload.items())
        return json.dumps(payload, ensure_ascii=True)
    if path.suffix.lower() == ".pdf" and PdfReader is not None:
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return ""


class LocalDocumentStore:
    def __init__(self, knowledge_dir: Path) -> None:
        self.knowledge_dir = knowledge_dir
        self.records: list[ChunkRecord] = []
        self.indexed_file_count = 0

    def _embedding_for_text(self, text: str) -> list[float]:
        return hashed_embedding(text)

    def reindex(self) -> int:
        records: list[ChunkRecord] = []
        indexed_files = 0
        for path in sorted(self.knowledge_dir.rglob("*")):
            if not path.is_file():
                continue
            text = _read_path(path)
            if not text.strip():
                continue
            indexed_files += 1
            title = path.stem.replace("_", " ").replace("-", " ").title()
            for index, chunk in enumerate(chunk_text(text)):
                record_id = f"{path.stem}-{index}"
                records.append(
                    ChunkRecord(
                        id=record_id,
                        title=title,
                        content=chunk,
                        uri=path.as_posix(),
                        source_type="knowledge",
                        metadata={"chunk": index, "path": path.as_posix()},
                        embedding=self._embedding_for_text(chunk),
                    )
                )
        self.records = records
        self.indexed_file_count = indexed_files
        return len(records)

    def stats(self) -> dict:
        return {
            "backend": "local",
            "knowledge_dir": self.knowledge_dir.as_posix(),
            "file_count": self.indexed_file_count,
            "chunk_count": len(self.records),
        }

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        query_embedding = self._embedding_for_text(query)
        scored: list[tuple[float, ChunkRecord]] = []
        for record in self.records:
            lexical = lexical_score(query, f"{record.title}\n{record.content}")
            semantic = cosine_similarity(query_embedding, record.embedding)
            score = (0.65 * max(semantic, 0.0)) + (0.35 * lexical)
            scored.append((score, record))
        scored.sort(key=lambda item: item[0], reverse=True)

        hits: list[SearchHit] = []
        for score, record in scored[:top_k]:
            hits.append(
                SearchHit(
                    id=record.id,
                    title=record.title,
                    content=record.content,
                    uri=record.uri,
                    source_type=record.source_type,
                    score=round(score, 4),
                    snippet=short_snippet(record.content),
                    metadata=record.metadata,
                )
            )
        return hits


class PineconeDocumentStore(LocalDocumentStore):
    def __init__(self, knowledge_dir: Path, api_key: str, index_name: str, namespace: str) -> None:
        super().__init__(knowledge_dir)
        if Pinecone is None:  # pragma: no cover - optional integration
            raise RuntimeError("pinecone package is not installed")
        self.index_name = index_name
        self.namespace = namespace
        self.last_upsert_count = 0
        self.client = Pinecone(api_key=api_key)
        self.vector_dimension = _index_dimension(self.client.describe_index(index_name))
        self.index = self.client.Index(index_name)

    def _embedding_for_text(self, text: str) -> list[float]:
        return hashed_embedding(text, dimension=self.vector_dimension)

    def upsert(self) -> int:
        if not self.records:
            self.reindex()
        payload = [
            {
                "id": record.id,
                "values": record.embedding,
                "metadata": {
                    "title": record.title,
                    "content": record.content,
                    "uri": record.uri,
                    "source_type": record.source_type,
                    **record.metadata,
                },
            }
            for record in self.records
        ]
        if payload:  # pragma: no branch
            self.index.upsert(vectors=payload, namespace=self.namespace)
        self.last_upsert_count = len(payload)
        return len(payload)

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:  # pragma: no cover - optional integration
        query_vector = self._embedding_for_text(query)
        response = self.index.query(
            namespace=self.namespace,
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
            include_values=False,
        )
        matches: Iterable = getattr(response, "matches", response.get("matches", []))
        hits: list[SearchHit] = []
        for match in matches:
            metadata = getattr(match, "metadata", None) or match.get("metadata", {})
            score = getattr(match, "score", None)
            if score is None:
                score = match.get("score", 0.0)
            identifier = getattr(match, "id", None) or match.get("id", "unknown")
            content = metadata.get("content", "")
            hits.append(
                SearchHit(
                    id=identifier,
                    title=metadata.get("title", "Knowledge"),
                    content=content,
                    uri=metadata.get("uri", identifier),
                    source_type=metadata.get("source_type", "knowledge"),
                    score=float(score),
                    snippet=short_snippet(content),
                    metadata=metadata,
                )
            )
        return hits

    def stats(self) -> dict:
        return {
            "backend": "pinecone",
            "knowledge_dir": self.knowledge_dir.as_posix(),
            "file_count": self.indexed_file_count,
            "chunk_count": len(self.records),
            "index_name": self.index_name,
            "namespace": self.namespace,
            "vector_dimension": self.vector_dimension,
            "last_upsert_count": self.last_upsert_count,
        }
