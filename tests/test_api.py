from __future__ import annotations

from pathlib import Path
import unittest

from fastapi.testclient import TestClient

from app.main import app


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_knowledge_query(self) -> None:
        response = self.client.post("/ask", json={"query": "How long are repeated queries cached?"})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["route"], "knowledge")
        self.assertIn("10 minutes", payload["answer"])
        self.assertFalse(payload["cache_hit"])

    def test_internet_query(self) -> None:
        response = self.client.post(
            "/ask",
            json={"query": "What does the latest demo web note say about search latency?"},
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["route"], "internet")
        self.assertIn("900", payload["answer"])

    def test_root_app(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("Research Console", response.text)

    def test_cache_hit(self) -> None:
        query = {"query": "What is the default top-k retrieval value?"}
        first = self.client.post("/ask", json=query)
        second = self.client.post("/ask", json=query)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertTrue(second.json()["cache_hit"])

    def test_health_details(self) -> None:
        response = self.client.get("/health/details")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertIn("knowledge_store", payload)
        self.assertIn("providers", payload)

    def test_reindex(self) -> None:
        response = self.client.post("/admin/reindex")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertGreater(payload["chunk_count"], 0)

    def test_upload_document(self) -> None:
        if not app.state.upload_enabled:
            self.skipTest("python-multipart is not installed in this interpreter")
        uploaded_path: Path | None = None
        try:
            response = self.client.post(
                "/admin/upload",
                files={"file": ("api-upload-test.txt", b"Knowledge upload test file.", "text/plain")},
            )
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["status"], "ok")
            self.assertGreater(payload["bytes_written"], 0)
            uploaded_path = Path(payload["saved_path"])
            self.assertTrue(uploaded_path.exists())
        finally:
            if uploaded_path and uploaded_path.exists():
                uploaded_path.unlink()
                self.client.post("/admin/reindex")

    def test_upload_rejects_unsupported_file(self) -> None:
        if not app.state.upload_enabled:
            self.skipTest("python-multipart is not installed in this interpreter")
        response = self.client.post(
            "/admin/upload",
            files={"file": ("api-upload-test.csv", b"bad,file", "text/csv")},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
