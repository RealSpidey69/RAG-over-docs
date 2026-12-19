from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import httpx
from uuid import uuid4

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from backend.answers import ChatGenerator, answer
from backend.app import create_app, read_pdf
from backend.retrieval import Index, Passage, chunks, embed
from evals.run import fixture_pdf


class PipelineTests(unittest.TestCase):
    def test_chunk_boundaries_and_embeddings(self):
        words = " ".join("word" + str(i) for i in range(70))
        fixed = list(chunks(words, "fixed"))
        overlap = list(chunks(words, "overlap"))
        self.assertTrue(fixed[1].startswith("word45 "))
        self.assertTrue(overlap[1].startswith("word30 "))
        raw = fixture_pdf(["Paragraph one.\n\nParagraph two."])
        self.assertEqual(list(chunks(read_pdf(raw)[0], "paragraph")), ["Paragraph one.", "Paragraph two."])
        self.assertEqual(embed("Wi-Fi loan"), embed("wi-fi loan"))
        self.assertAlmostEqual(sum(weight ** 2 for weight in embed("Wi-Fi loan")), 1)

    def test_upload_ask_cite_and_workspace_isolation(self):
        qdrant = QdrantClient(":memory:")
        self.addCleanup(qdrant.close)
        client = TestClient(create_app(Index(qdrant)))
        workspace = {"X-Workspace": str(uuid4())}
        pdf = fixture_pdf(["The library opens at noon.", "The library lends Wi-Fi hotspots for 14 days."])
        with client:
            invalid = client.post("/api/documents", headers=workspace, files={"file": ("invalid.pdf", b"bad")})
            self.assertEqual(invalid.status_code, 400)
            uploaded = client.post("/api/documents", headers=workspace,
                                   files={"file": ("manual.pdf", pdf, "application/pdf")},
                                   data={"strategy": "paragraph"})
            self.assertEqual(uploaded.status_code, 201)
            question = {"question": "How long does the library lend Wi-Fi hotspots?",
                        "document_id": uploaded.json()["id"]}
            result = client.post("/api/ask", headers=workspace, json=question).json()
            self.assertIn("14 days", result["answer"])
            self.assertEqual(result["citations"][0]["page"], 2)
            self.assertEqual(result["citations"][0]["filename"], "manual.pdf")
            self.assertEqual(result["claims"][0]["citation"], result["citations"][0]["id"])
            other = client.post("/api/ask", headers={"X-Workspace": str(uuid4())}, json=question).json()
            self.assertTrue(other["abstained"])
            self.assertEqual(other["citations"], [])

    def test_qdrant_persists_index(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "qdrant")
            qdrant = QdrantClient(path=path)
            index = Index(qdrant)
            index.add("paper", "service.pdf", ["The commuter train leaves at 09:10."], "fixed")
            qdrant.close()
            qdrant = QdrantClient(path=path)
            try:
                passages = Index(qdrant).retrieve("paper", "When does the commuter train leave?")
                self.assertIn("09:10", answer("When does the commuter train leave?", passages)["answer"])
            finally:
                qdrant.close()

    def test_chat_generator_validates_citation_ids(self):
        passage = Passage("doc", "manual.pdf", 2, "The door opens at noon.")
        generator = ChatGenerator("https://example.invalid/v1", "test-model", None)
        request = httpx.Request("POST", generator.url)

        def model_reply(source):
            content = '{"claims":[{"text":"It opens at noon.","source":%d}]}' % source
            return httpx.Response(200, request=request, json={"choices":[{"message":{"content":content}}]})

        with patch("backend.answers.httpx.post", return_value=model_reply(1)):
            result = answer("When does it open?", [passage], generator)
            self.assertEqual(result["citations"][0]["page"], 2)
        with patch("backend.answers.httpx.post", return_value=model_reply(3)):
            with self.assertRaisesRegex(ValueError, "malformed citations"):
                answer("When does it open?", [passage], generator)
