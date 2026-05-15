from pathlib import Path

from app.config import settings
from app.schemas import Chunk, Document
from app.services.chunker import build_chunks
from app.services.html_parser import parse_sop_html


class DocumentStore:
    def __init__(self, data_dir: Path | None = None):
        self.data_dir = data_dir or settings.data_path
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []
        self.by_id: dict[str, Document] = {}
        self.by_filename: dict[str, Document] = {}

    def load(self) -> None:
        documents: list[Document] = []
        chunks: list[Chunk] = []
        if not self.data_dir.exists():
            self.documents = []
            self.chunks = []
            self.by_id = {}
            self.by_filename = {}
            return
        for path in sorted(self.data_dir.glob("*.html")):
            html = path.read_text(encoding="utf-8")
            doc_id = path.stem
            document, sections = parse_sop_html(doc_id, path.name, html)
            documents.append(document)
            chunks.extend(
                build_chunks(
                    document,
                    sections,
                    chunk_size=settings.chunk_size,
                    overlap_ratio=settings.chunk_overlap_ratio,
                    min_chunk_size=settings.min_chunk_size,
                )
            )
        self.documents = documents
        self.chunks = chunks
        self.by_id = {doc.id: doc for doc in documents}
        self.by_filename = {doc.filename: doc for doc in documents}

    def add_document(self, doc_id: str, html: str) -> Document:
        filename = f"{doc_id}.html"
        document, sections = parse_sop_html(doc_id, filename, html)
        new_chunks = build_chunks(
            document,
            sections,
            chunk_size=settings.chunk_size,
            overlap_ratio=settings.chunk_overlap_ratio,
            min_chunk_size=settings.min_chunk_size,
        )
        self.documents = [doc for doc in self.documents if doc.id != doc_id] + [document]
        self.chunks = [chunk for chunk in self.chunks if chunk.doc_id != doc_id] + new_chunks
        self.by_id[document.id] = document
        self.by_filename[document.filename] = document
        return document


store = DocumentStore()
