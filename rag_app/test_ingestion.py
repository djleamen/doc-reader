"""
Tests of uploading, indexing and querying with a real vector store.

Only the embedding model is replaced, so no API key or download is needed.
"""

import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from unittest import skipUnless
from unittest.mock import patch

import httpx
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_core.documents import Document as Chunk
from langchain_core.embeddings import DeterministicFakeEmbedding
from openai import RateLimitError

from rag_app import views
from rag_app.models import Document
from src.config import settings
from src.rag_engine import RAGEngine
from src.vector_store import DocumentIndex

ROOT = Path(__file__).resolve().parent.parent


class IndexTestMixin:
    """Keep indexes in a temporary directory and use fake embeddings."""

    def setUp(self) -> None:
        """Replace the settings and embeddings that reach outside the test."""
        super().setUp()
        directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.embeddings = DeterministicFakeEmbedding(size=16)
        for patcher in (
            patch.object(settings, "index_dir", str(self.directory)),
            patch.object(settings, "openai_api_key", "test"),
            patch.object(settings, "use_local_embeddings", False),
            patch.dict("os.environ", {"OPENAI_API_KEY": "test", "USE_LOCAL_EMBEDDINGS": "false"}),
            patch("src.vector_store.OpenAIEmbeddings", return_value=self.embeddings),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def contents(index: DocumentIndex) -> list:
        """Return the text of every chunk that a search can reach."""
        return sorted(chunk.page_content for chunk in index.search("query", 1000))


class FaissIndexTest(IndexTestMixin, SimpleTestCase):
    """Check the default vector store."""

    def test_concurrent_uploads_keep_vectors_with_their_text(self) -> None:
        """Overlapping uploads to one index must not mix up their entries."""
        index = DocumentIndex("shared")
        index.add_documents([Chunk(page_content="seed")])
        add_to_docstore = InMemoryDocstore.add

        def finish_in_reverse(docstore: InMemoryDocstore, chunks: dict) -> None:
            """Make the uploads that start first take longest."""
            number = int(next(iter(chunks.values())).page_content)
            time.sleep((8 - number) * 0.02)
            add_to_docstore(docstore, chunks)

        texts = [str(number) for number in range(8)]
        with patch.object(InMemoryDocstore, "add", finish_in_reverse), \
                ThreadPoolExecutor(len(texts)) as pool:
            list(pool.map(
                lambda text: index.vector_store.add_documents([Chunk(page_content=text)]), texts))

        found = [index.search(text, 1)[0].page_content for text in texts]
        self.assertEqual(found, texts)

    def test_metadata_describes_the_whole_index(self) -> None:
        """Adding to a reloaded index must count the chunks already in it."""
        DocumentIndex("saved").add_documents([Chunk(page_content="first")])
        index = DocumentIndex("saved")
        index.add_documents([Chunk(page_content="second")])
        self.assertEqual(self.contents(index), ["first", "second"])
        metadata = json.loads((self.directory / "saved" / "metadata.json").read_text())
        self.assertEqual(metadata["total_chunks"], 2)


@skipUnless(find_spec("chromadb"), "chromadb is optional")
class ChromaIndexTest(IndexTestMixin, SimpleTestCase):
    """Check the optional vector store."""

    def test_indexes_are_separate_persistent_and_clearable(self) -> None:
        """Indexes must not share chunks, and must survive being reopened."""
        with patch.object(settings, "vector_db_type", "chroma"):
            first, second = DocumentIndex("first"), DocumentIndex("second")
            first.add_documents([Chunk(page_content="one")])
            second.add_documents([Chunk(page_content="two")])
            self.assertEqual(self.contents(first), ["one"])
            self.assertEqual(self.contents(DocumentIndex("second")), ["two"])

            first.clear_index()
            self.assertEqual(self.contents(first), [])
            first.add_documents([Chunk(page_content="three")])
            self.assertEqual(self.contents(DocumentIndex("first")), ["three"])


class EngineSettingsTest(IndexTestMixin, SimpleTestCase):
    """Check that documented settings reach the engine."""

    def test_coherence_validation_can_be_disabled(self) -> None:
        """ENABLE_COHERENCE_VALIDATION=False must turn validation off."""
        for enabled in (True, False):
            with patch.object(settings, "enable_coherence_validation", enabled):
                self.assertEqual(RAGEngine("any").enable_coherence_validation, enabled)


@override_settings(SECURE_SSL_REDIRECT=False)
class UploadAndQueryTest(IndexTestMixin, TestCase):
    """Check the endpoints end to end, without the language model."""

    def setUp(self) -> None:
        """Sign in and start without cached engines."""
        super().setUp()
        media = override_settings(MEDIA_ROOT=self.directory / "media")
        media.enable()
        self.addCleanup(media.disable)
        views._rag_engines.clear()
        self.addCleanup(views._rag_engines.clear)
        self.client.raise_request_exception = False
        self.client.force_login(User.objects.create_user("uploader"))

    def upload(self, *files: tuple) -> dict:
        """Upload files given as (name, content) pairs."""
        return self.client.post("/api/upload-documents/", {
            "files": [SimpleUploadedFile(*file) for file in files], "index_name": "docs",
        }).json()

    def test_unreadable_files_are_reported_as_errors(self) -> None:
        """A damaged or empty file must not count as processed."""
        result = self.upload(("good.txt", b"hello"), ("bad.pdf", b"not a pdf"), ("blank.txt", b" "))
        self.assertEqual(result["files_processed"], ["good.txt"])
        self.assertEqual([error.split(":")[0] for error in result["errors"]],
                         ["bad.pdf", "blank.txt"])
        self.assertEqual(Document.objects.filter(processed=True).count(), 1)
        stats = self.client.get("/api/index-stats/?index_name=docs").json()["stats"]
        self.assertEqual((stats["document_count"], stats["chunk_count"]), (1, 1))

    def test_embedding_quota_failure_is_reported(self) -> None:
        """Running out of credits while searching must give the documented 503."""
        self.upload(("good.txt", b"hello"))
        error = RateLimitError(
            "secret detail",
            response=httpx.Response(429, request=httpx.Request("POST", "https://example.com")),
            body={"type": "insufficient_quota"},
        )
        for endpoint in ("query", "conversational-query"):
            with patch.object(DeterministicFakeEmbedding, "embed_query", side_effect=error):
                response = self.client.post(
                    f"/api/{endpoint}/", {"question": "hi", "index_name": "docs"},
                    content_type="application/json")
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["error_code"], "openai_quota_exceeded")

    def test_querying_an_empty_index_is_not_an_error(self) -> None:
        """An index with no readable documents has no sources to answer from."""
        self.upload(("blank.txt", b" "))
        response = self.client.post(
            "/api/query/", {"question": "hi", "index_name": "docs"},
            content_type="application/json")
        self.assertEqual(response.status_code, 200)
        self.assertIn("couldn't find", response.json()["answer"])


class CommandLineTest(SimpleTestCase):
    """Check the entry point as a user runs it."""

    def test_cli_options_reach_the_cli(self) -> None:
        """Options after "cli" belong to the CLI's own parser."""
        for args in (["interactive", "--conversational", "--help"], ["--index-name", "x", "list"]):
            result = subprocess.run([sys.executable, "main.py", "cli", *args],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
