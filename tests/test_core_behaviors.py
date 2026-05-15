import asyncio
import json
from unittest.mock import AsyncMock, patch
import unittest

from fastapi.testclient import TestClient


class HtmlParserTests(unittest.TestCase):
    def test_parser_removes_non_content_nodes_and_extracts_sections(self):
        from app.services.html_parser import parse_sop_html

        html = """
        <html><head><title>Fallback</title><style>.x{color:red}</style></head>
        <body>
          <header><h1>Demo SOP</h1><p>文档编号：SOP-999 | 版本：v1</p></header>
          <script>var replicationLag = 10;</script>
          <noscript>hidden noscript text</noscript>
          <main>
            <h2>一、职责</h2><p>正文内容。</p>
            <h3>场景一：OOM</h3><p>OOM 处理步骤。</p>
            <p hidden>hidden text</p>
            <p style="display: none">display none text</p>
          </main>
          <footer>footer text</footer>
        </body></html>
        """

        document, sections = parse_sop_html("sop-999", "sop-999.html", html)

        self.assertEqual(document.title, "Demo SOP")
        self.assertIn("正文内容", document.text)
        self.assertNotIn("replicationLag", document.text)
        self.assertNotIn("hidden noscript text", document.text)
        self.assertNotIn("display none text", document.text)
        self.assertEqual([section.heading_path for section in sections], ["一、职责", "一、职责 > 场景一：OOM"])

    def test_parser_decodes_html_entities_and_uses_title_fallback(self):
        from app.services.html_parser import parse_sop_html

        html = """
        <html><head><title>网络&amp;CDN SOP</title></head>
        <body><main><h2>一&period;职责</h2><p>IDC&amp;CDN&amp;DNS 值班。</p></main></body></html>
        """

        document, sections = parse_sop_html("sop-010", "sop-010.html", html)

        self.assertEqual(document.title, "网络&CDN SOP")
        self.assertIn("IDC&CDN&DNS", document.text)
        self.assertEqual(sections[0].heading_path, "一.职责")

    def test_parser_decodes_nonstandard_named_entities(self):
        from app.services.html_parser import parse_sop_html

        html = """
        <html><body><main>
          <h2>Step&period;One&colon;Deploy&rarr;Verify</h2>
          <p>alpha&comma; beta&semi; gamma&rarr;delta</p>
        </main></body></html>
        """

        document, sections = parse_sop_html("sop-012", "sop-012.html", html)

        self.assertIn("Step.One:Deploy\u2192Verify", document.text)
        self.assertIn("alpha, beta; gamma\u2192delta", document.text)
        self.assertEqual(sections[0].heading_path, "Step.One:Deploy\u2192Verify")

    def test_parser_falls_back_to_body_text_when_no_h2_or_h3_exists(self):
        from app.services.html_parser import parse_sop_html

        html = "<html><body><h1>Simple</h1><main><p>只有正文没有章节。</p></main></body></html>"

        document, sections = parse_sop_html("sop-011", "sop-011.html", html)

        self.assertEqual(document.title, "Simple")
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].heading_path, "全文")


class ChunkerTests(unittest.TestCase):
    def test_chunks_preserve_heading_and_embedding_text(self):
        from app.schemas import Document, Section
        from app.services.chunker import build_chunks

        document = Document(
            id="sop-999",
            filename="sop-999.html",
            title="Demo SOP",
            text="完整正文",
            html="<html></html>",
        )
        sections = [
            Section(heading_path="一、职责", text="短文本"),
            Section(heading_path="二、处理", text="第一句很长。" * 80),
        ]

        chunks = build_chunks(document, sections, chunk_size=120, overlap_ratio=0.3, min_chunk_size=20)

        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(chunk.heading_path in chunk.embedding_text for chunk in chunks))
        self.assertTrue(all(chunk.title in chunk.embedding_text for chunk in chunks))
        handling_chunks = [chunk for chunk in chunks if chunk.heading_path == "二、处理"]
        self.assertGreaterEqual(len(handling_chunks), 2)
        self.assertTrue(all(chunk.heading_path == "二、处理" for chunk in handling_chunks))

    def test_chunker_rejects_invalid_chunk_parameters(self):
        from app.schemas import Document, Section
        from app.services.chunker import build_chunks

        document = Document(
            id="sop-999",
            filename="sop-999.html",
            title="Demo SOP",
            text="完整正文",
            html="<html></html>",
        )
        sections = [Section(heading_path="一、职责", text="短文本")]

        with self.assertRaises(ValueError):
            build_chunks(document, sections, chunk_size=100, overlap_ratio=1.0, min_chunk_size=20)
        with self.assertRaises(ValueError):
            build_chunks(document, sections, chunk_size=100, overlap_ratio=0.2, min_chunk_size=100)


class ToolValidationTests(unittest.TestCase):
    def test_read_file_args_reject_unsafe_names(self):
        from app.schemas import ReadFileArgs

        for fname in ["../sop-001.html", "nested/sop-001.html", "sop-*.html", "README.md"]:
            with self.subTest(fname=fname):
                with self.assertRaises(ValueError):
                    ReadFileArgs(fname=fname)

        self.assertEqual(ReadFileArgs(fname="sop-001.html").fname, "sop-001.html")
        self.assertEqual(ReadFileArgs(fname="sop-index.json").fname, "sop-index.json")

    def test_read_file_reads_only_data_file_and_reports_missing_file(self):
        from app.agent.tools import readFile

        content = readFile("sop-001.html")
        self.assertIn("后端服务 On-Call SOP", content)

        with self.assertRaises(FileNotFoundError):
            readFile("sop-999.html")


class RrfTests(unittest.TestCase):
    def test_rrf_fuses_by_chunk_id_and_orders_by_rrf_score(self):
        from app.schemas import BM25ChunkResult, VectorChunkResult
        from app.services.rrf import rrf_fusion

        bm25 = [
            BM25ChunkResult(
                chunk_id="a",
                doc_id="sop-001",
                filename="sop-001.html",
                title="A",
                heading_path="h",
                text="text",
                embedding_text="A\nh\ntext",
                bm25_score=3.0,
            ),
            BM25ChunkResult(
                chunk_id="b",
                doc_id="sop-002",
                filename="sop-002.html",
                title="B",
                heading_path="h",
                text="text",
                embedding_text="B\nh\ntext",
                bm25_score=2.0,
            ),
        ]
        vector = [
            VectorChunkResult(
                chunk_id="b",
                doc_id="sop-002",
                filename="sop-002.html",
                title="B",
                heading_path="h",
                text="text",
                vector_score=0.9,
            )
        ]

        fused = rrf_fusion(bm25, vector, rrf_k=60, top_k=10)

        self.assertEqual([item.chunk_id for item in fused], ["b", "a"])
        self.assertTrue(fused[0].from_bm25)
        self.assertTrue(fused[0].from_vector)
        self.assertEqual(fused[0].rank_bm25, 2)
        self.assertEqual(fused[0].rank_vector, 1)

    def test_rrf_handles_single_source_and_top_k(self):
        from app.schemas import BM25ChunkResult
        from app.services.rrf import rrf_fusion

        bm25 = [
            BM25ChunkResult(
                chunk_id=str(idx),
                doc_id=f"sop-{idx:03d}",
                filename=f"sop-{idx:03d}.html",
                title="T",
                heading_path="h",
                text="text",
                embedding_text="T\nh\ntext",
                bm25_score=float(10 - idx),
            )
            for idx in range(1, 4)
        ]

        fused = rrf_fusion(bm25, [], rrf_k=60, top_k=2)

        self.assertEqual([item.chunk_id for item in fused], ["1", "2"])
        self.assertTrue(all(item.from_bm25 and not item.from_vector for item in fused))


class V1SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.main import app

        cls.client = TestClient(app)

    def test_v1_acceptance_queries(self):
        cases = {
            "OOM": ["sop-001"],
            "CDN": ["sop-003", "sop-010"],
            "replication": [],
        }

        for query, expected_ids in cases.items():
            with self.subTest(query=query):
                response = self.client.get("/v1/search", params={"q": query})
                self.assertEqual(response.status_code, 200)
                ids = [item["id"] for item in response.json()["results"]]
                for expected_id in expected_ids:
                    self.assertIn(expected_id, ids)
                if not expected_ids:
                    self.assertEqual(ids, [])

        fault_response = self.client.get("/v1/search", params={"q": "故障"})
        self.assertEqual(fault_response.status_code, 200)
        self.assertGreaterEqual(len(fault_response.json()["results"]), 5)

        amp_response = self.client.get("/v1/search?q=%26")
        self.assertEqual(amp_response.status_code, 200)
        self.assertGreaterEqual(len(amp_response.json()["results"]), 1)

    def test_v1_handles_empty_and_whitespace_queries(self):
        for query in ["", "   "]:
            with self.subTest(query=repr(query)):
                response = self.client.get("/v1/search", params={"q": query})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["results"], [])

    def test_v1_document_post_indexes_cleaned_html(self):
        html = """
        <html><body><header><h1>临时 SOP</h1></header>
        <script>var secretKeyword = "only-script";</script>
        <main><h2>一、处理</h2><p>唯一正文词 zzz-oncall-edge。</p></main></body></html>
        """
        created = self.client.post("/v1/documents", json={"id": "tmp-edge", "html": html})
        self.assertEqual(created.status_code, 201)

        hit = self.client.get("/v1/search", params={"q": "zzz-oncall-edge"})
        self.assertIn("tmp-edge", [item["id"] for item in hit.json()["results"]])

        miss = self.client.get("/v1/search", params={"q": "secretKeyword"})
        self.assertNotIn("tmp-edge", [item["id"] for item in miss.json()["results"]])


class RouterPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.main import app

        cls.client = TestClient(app)

    def test_version_pages_render(self):
        for path in ["/v1", "/v2", "/v3"]:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn("text/html", response.headers["content-type"])

    def test_v3_page_has_valid_send_button_markup(self):
        response = self.client.get("/v3")

        self.assertIn("<button", response.text)
        self.assertIn("</button>", response.text)
        self.assertNotIn("/button>", response.text.replace("</button>", ""))

    def test_pages_bind_forms_with_explicit_dom_lookup(self):
        v2 = self.client.get("/v2").text
        v3 = self.client.get("/v3").text

        self.assertIn('document.getElementById("form")', v2)
        self.assertIn('document.getElementById("q")', v2)
        self.assertIn('document.getElementById("form")', v3)
        self.assertIn('document.getElementById("message")', v3)
        self.assertIn("请求失败", v2)
        self.assertIn("请求失败", v3)


class ExternalServiceBoundaryTests(unittest.TestCase):
    def test_dashscope_client_requires_api_key(self):
        from app.services.embedding_client import DashScopeEmbeddingClient

        with self.assertRaises(ValueError):
            DashScopeEmbeddingClient(api_key=None, model="text-embedding-v4", dimension=1024)

    def test_vector_build_respects_dashscope_batch_limit(self):
        from app.schemas import Chunk
        from app.services.vector_search import MilvusLiteSearchService

        class FakeEmbeddingClient:
            def __init__(self):
                self.batch_sizes = []

            async def embed_documents(self, texts):
                self.batch_sizes.append(len(texts))
                return [[0.1, 0.2] for _ in texts]

        class FakeMilvusClient:
            def __init__(self):
                self.rows = []

            def has_collection(self, collection_name):
                return True

            def load_collection(self, collection_name):
                pass

            def query(self, collection_name, filter, output_fields, limit):
                return []

            def insert(self, collection_name, data):
                self.rows.extend(data)

        embedding_client = FakeEmbeddingClient()
        service = MilvusLiteSearchService(
            uri="./runtime/test.db",
            collection_name="test_chunks",
            embedding_client=embedding_client,
            dimension=2,
        )
        service._client = FakeMilvusClient()
        chunks = [
            Chunk(
                chunk_id=f"chunk-{idx}",
                doc_id="sop-001",
                filename="sop-001.html",
                title="Demo",
                heading_path="一、职责",
                text=f"text {idx}",
                embedding_text=f"Demo\n一、职责\ntext {idx}",
            )
            for idx in range(11)
        ]

        asyncio.run(service.build(chunks))

        self.assertEqual(embedding_client.batch_sizes, [10, 1])

    def test_vector_build_loads_released_collection_without_drop(self):
        from app.schemas import Chunk
        from app.services.vector_search import MilvusLiteSearchService

        class FakeEmbeddingClient:
            async def embed_documents(self, texts):
                return [[0.1, 0.2] for _ in texts]

        class ReleasedCollectionClient:
            def __init__(self):
                self.query_calls = 0
                self.load_calls = 0
                self.drop_calls = 0

            def has_collection(self, collection_name):
                return True

            def load_collection(self, collection_name):
                self.load_calls += 1

            def query(self, collection_name, filter, output_fields, limit):
                self.query_calls += 1
                if self.query_calls == 1:
                    raise RuntimeError("Collection is in state released")
                return [{"chunk_id": "chunk-1"}]

            def drop_collection(self, collection_name):
                self.drop_calls += 1

        service = MilvusLiteSearchService(
            uri="./runtime/test.db",
            collection_name="test_chunks",
            embedding_client=FakeEmbeddingClient(),
            dimension=2,
        )
        service._client = ReleasedCollectionClient()
        chunks = [
            Chunk(
                chunk_id="chunk-1",
                doc_id="sop-001",
                filename="sop-001.html",
                title="Demo",
                heading_path="一、职责",
                text="text",
                embedding_text="Demo\n一、职责\ntext",
            )
        ]

        asyncio.run(service.build(chunks))

        self.assertTrue(service.ready)
        self.assertGreaterEqual(service._client.load_calls, 1)
        self.assertEqual(service._client.drop_calls, 0)

    def test_vector_collection_uses_string_chunk_id_primary_key(self):
        from app.services.vector_search import MilvusLiteSearchService

        class FakeMilvusClient:
            def __init__(self):
                self.create_kwargs = None

            def create_collection(self, **kwargs):
                self.create_kwargs = kwargs

        service = MilvusLiteSearchService(
            uri="./runtime/test.db",
            collection_name="test_chunks",
            embedding_client=object(),
            dimension=2,
        )
        service._client = FakeMilvusClient()

        service._create_collection()

        self.assertEqual(service._client.create_kwargs["primary_field_name"], "chunk_id")
        self.assertEqual(service._client.create_kwargs["id_type"], "string")
        self.assertEqual(service._client.create_kwargs["max_length"], 128)

    def test_v2_reports_missing_embedding_key_cleanly(self):
        from app.main import app
        from app.config import settings
        from app.routers import v2

        old_key = settings.dashscope_api_key
        old_vector_service = v2.vector_service
        try:
            settings.dashscope_api_key = None
            v2.vector_service = None
            client = TestClient(app)
            response = client.get("/v2/search", params={"q": "服务器挂了"})
        finally:
            settings.dashscope_api_key = old_key
            v2.vector_service = old_vector_service

        self.assertEqual(response.status_code, 503)
        self.assertIn("DASHSCOPE_API_KEY", response.json()["detail"])

    def test_v2_does_not_cache_vector_service_when_build_fails(self):
        from app.config import settings
        from app.routers import v2

        class FailingVectorService:
            ready = False

            def __init__(self, **kwargs):
                pass

            async def build(self, chunks):
                raise RuntimeError("build failed")

        old_key = settings.dashscope_api_key
        old_vector_service = v2.vector_service
        try:
            settings.dashscope_api_key = "test-key"
            v2.vector_service = None
            with patch("app.routers.v2.MilvusLiteSearchService", FailingVectorService):
                with self.assertRaises(RuntimeError):
                    asyncio.run(v2.get_vector_service())
            self.assertIsNone(v2.vector_service)
        finally:
            settings.dashscope_api_key = old_key
            v2.vector_service = old_vector_service

    def test_v2_search_returns_json_error_when_vector_startup_fails(self):
        from app.main import app

        client = TestClient(app)
        with patch("app.routers.v2.get_vector_service", new=AsyncMock(side_effect=RuntimeError("boom"))):
            response = client.get("/v2/search", params={"q": "服务器挂了"})

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "boom")

    def test_agent_stream_emits_error_when_llm_key_missing(self):
        from app.agent.runner import run_agent

        async def collect_events():
            queue = asyncio.Queue()
            await run_agent("服务 OOM 了怎么办？", queue, hybrid_search_service=None, llm_client=None)
            events = []
            while not queue.empty():
                events.append(await queue.get())
            return events

        events = asyncio.run(collect_events())
        event_types = [event["type"] for event in events]
        self.assertIn("agent_start", event_types)
        self.assertIn("error", event_types)
        self.assertEqual(event_types[-1], "done")

    def test_v3_event_stream_stops_when_request_disconnects(self):
        from app.routers.v3 import _event_stream
        from app.schemas import ChatRequest

        class DisconnectedRequest:
            def __init__(self):
                self.calls = 0

            async def is_disconnected(self):
                self.calls += 1
                return True

        async def slow_agent(message, queue, hybrid):
            await asyncio.sleep(10)

        async def collect_events():
            request = DisconnectedRequest()
            with patch("app.routers.v3.get_vector_service", new=AsyncMock(return_value=object())), \
                 patch("app.routers.v3.run_agent", new=slow_agent):
                events = []
                async for raw in _event_stream(ChatRequest(message="hello"), request):
                    events.append(raw)
                return events, request.calls

        events, disconnect_checks = asyncio.run(collect_events())

        self.assertEqual(events, [])
        self.assertGreaterEqual(disconnect_checks, 1)

    def test_v3_event_stream_emits_error_when_vector_startup_fails(self):
        from app.routers.v3 import _event_stream
        from app.schemas import ChatRequest

        async def collect_events():
            with patch("app.routers.v3.get_vector_service", new=AsyncMock(side_effect=RuntimeError("boom"))):
                events = []
                async for raw in _event_stream(ChatRequest(message="hello")):
                    events.append(json.loads(raw.removeprefix("data: ").strip()))
                return events

        events = asyncio.run(collect_events())

        self.assertEqual([event["type"] for event in events], ["agent_start", "error", "done"])
        self.assertEqual(events[1]["error"], "boom")

    def test_llm_client_defaults_to_dashscope_qwen_max(self):
        from app.agent.llm import OpenAICompatibleLLMClient

        with patch("app.agent.llm.settings.llm_api_key", "llm-key"), \
             patch("app.agent.llm.settings.dashscope_api_key", None), \
             patch("app.agent.llm.settings.llm_provider", "dashscope"), \
             patch("app.agent.llm.settings.llm_base_url", None), \
             patch("app.agent.llm.settings.llm_model", "qwen-max"):
            client = OpenAICompatibleLLMClient()

        self.assertEqual(client.api_key, "llm-key")
        self.assertEqual(client.base_url, "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.assertEqual(client.model, "qwen-max")

    def test_dashscope_llm_can_reuse_dashscope_api_key(self):
        from app.agent.llm import OpenAICompatibleLLMClient

        with patch("app.agent.llm.settings.llm_api_key", None), \
             patch("app.agent.llm.settings.dashscope_api_key", "dashscope-key"), \
             patch("app.agent.llm.settings.llm_provider", "dashscope"), \
             patch("app.agent.llm.settings.llm_base_url", None), \
             patch("app.agent.llm.settings.llm_model", "qwen-max"):
            client = OpenAICompatibleLLMClient()

        self.assertEqual(client.api_key, "dashscope-key")
        self.assertEqual(client.base_url, "https://dashscope.aliyuncs.com/compatible-mode/v1")


if __name__ == "__main__":
    unittest.main()
