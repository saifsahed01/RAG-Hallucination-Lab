import hashlib
import re
from io import BytesIO
from pathlib import Path
from pypdf import PdfReader

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def compute_file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    if suffix in {".md", ".txt"}:
        return data.decode("utf-8", errors="replace")
    raise ValueError(f"Unsupported file type: {suffix}")


def _split_long_segment(segment: str, chunk_size: int, overlap: int) -> list[str]:
    if len(segment) <= chunk_size:
        return [segment]
    step = max(1, chunk_size - overlap)
    parts: list[str] = []
    start = 0
    while start < len(segment):
        end = min(len(segment), start + chunk_size)
        piece = segment[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(segment):
            break
        start += step
    return parts


def chunk_text(
    text: str,
    doc_id: str,
    filename: str,
    chunk_size: int = 700,
    overlap: int = 120,
) -> list[dict]:
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    raw_segments = SENTENCE_SPLIT_RE.split(normalized)
    units: list[str] = []
    for seg in raw_segments:
        seg = seg.strip()
        if seg:
            units.extend(_split_long_segment(seg, chunk_size=chunk_size, overlap=overlap))

    chunks: list[dict] = []
    current: list[str] = []
    current_len = 0
    idx = 0

    for unit in units:
        unit_len = len(unit)
        if current and current_len + unit_len + 1 > chunk_size:
            chunks.append({
                "id": f"{doc_id}_c{idx}",
                "document": " ".join(current).strip(),
                "metadata": {
                    "doc_id": doc_id,
                    "filename": filename,
                    "chunk_index": idx,
                },
            })
            idx += 1

            kept: list[str] = []
            kept_len = 0
            for prev in reversed(current):
                if kept_len + len(prev) > overlap and kept:
                    break
                kept.insert(0, prev)
                kept_len += len(prev) + 1
            current = kept
            current_len = sum(len(s) for s in current) + max(0, len(current) - 1)

        current.append(unit)
        current_len += unit_len + (1 if len(current) > 1 else 0)

    if current:
        chunks.append({
            "id": f"{doc_id}_c{idx}",
            "document": " ".join(current).strip(),
            "metadata": {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": idx,
            },
        })

    return chunks