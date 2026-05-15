import hashlib
import re

from app.schemas import Chunk, Document, Section


def split_sentences(text: str) -> list[str]:
    pieces = re.split(r"(?<=[。！？!?；;])", text)
    return [piece.strip() for piece in pieces if piece.strip()]


def stable_chunk_id(doc_id: str, heading_path: str, idx: int) -> str:
    digest = hashlib.sha1(f"{doc_id}:{heading_path}:{idx}".encode("utf-8")).hexdigest()[:8]
    return f"{doc_id}::chunk-{idx:04d}-{digest}"


def split_long_section(
    text: str,
    chunk_size: int,
    overlap_ratio: float,
    min_chunk_size: int,
) -> list[str]:
    sentences = split_sentences(text)
    if not sentences:
        return [text[:chunk_size]]
    overlap_size = int(chunk_size * overlap_ratio)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for sentence in sentences:
        if current and current_len + len(sentence) > chunk_size:
            chunks.append("".join(current).strip())
            overlap: list[str] = []
            overlap_len = 0
            for prev in reversed(current):
                if overlap_len + len(prev) > overlap_size:
                    break
                overlap.insert(0, prev)
                overlap_len += len(prev)
            current = overlap
            current_len = sum(len(item) for item in current)
        current.append(sentence)
        current_len += len(sentence)
    if current:
        tail = "".join(current).strip()
        if tail and (len(tail) >= min_chunk_size or not chunks):
            chunks.append(tail)
        elif chunks and tail:
            chunks[-1] = (chunks[-1] + tail).strip()
    return chunks


def build_chunks(
    document: Document,
    sections: list[Section],
    chunk_size: int = 600,
    overlap_ratio: float = 0.3,
    min_chunk_size: int = 120,
) -> list[Chunk]:
    if int(chunk_size * overlap_ratio) >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    if min_chunk_size >= chunk_size:
        raise ValueError("min_chunk_size must be smaller than chunk_size")

    chunks: list[Chunk] = []
    for section in sections:
        section_text = section.text.strip()
        texts = (
            [section_text]
            if len(section_text) <= chunk_size
            else split_long_section(section_text, chunk_size, overlap_ratio, min_chunk_size)
        )
        for text in texts:
            if not text:
                continue
            idx = len(chunks) + 1
            embedding_text = f"{document.title}\n{section.heading_path}\n{text}"
            chunks.append(
                Chunk(
                    chunk_id=stable_chunk_id(document.id, section.heading_path, idx),
                    doc_id=document.id,
                    filename=document.filename,
                    title=document.title,
                    heading_path=section.heading_path,
                    text=text,
                    embedding_text=embedding_text,
                )
            )
    return chunks
