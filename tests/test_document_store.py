from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from app.retrieval.document_store import PineconeDocumentStore, _index_dimension


class DocumentStoreTests(unittest.TestCase):
    def test_index_dimension_reads_top_level_dimension(self) -> None:
        self.assertEqual(_index_dimension({"dimension": 1024}), 1024)

    def test_index_dimension_reads_embed_dimension(self) -> None:
        self.assertEqual(_index_dimension({"embed": {"dimension": 768}}), 768)

    def test_pinecone_embedding_matches_configured_dimension(self) -> None:
        store = object.__new__(PineconeDocumentStore)
        store.vector_dimension = 1024
        vector = store._embedding_for_text("Latency and relevance checks")
        self.assertEqual(len(vector), 1024)

    def test_reindex_uses_pinecone_vector_dimension(self) -> None:
        with TemporaryDirectory() as tmpdir:
            knowledge_dir = Path(tmpdir)
            (knowledge_dir / "note.md").write_text("A short knowledge note for Pinecone.", encoding="utf-8")

            store = object.__new__(PineconeDocumentStore)
            store.knowledge_dir = knowledge_dir
            store.records = []
            store.indexed_file_count = 0
            store.vector_dimension = 1024

            chunk_count = store.reindex()

            self.assertEqual(chunk_count, 1)
            self.assertEqual(len(store.records), 1)
            self.assertEqual(len(store.records[0].embedding), 1024)


if __name__ == "__main__":
    unittest.main()
