import pytest
from app.evaluator import ClaimVerdict, EvaluationReport
from app.ingestion import chunk_text, compute_file_hash, extract_text_from_bytes


def test_chunk_text_creates_overlapping_chunks():
    sample = "A" * 1500
    chunks = chunk_text(sample, doc_id="doc1", filename="sample.txt", chunk_size=600, overlap=100)
    assert len(chunks) >= 3
    assert chunks[0]["id"] == "doc1_c0"
    assert chunks[0]["metadata"]["chunk_index"] == 0


def test_empty_text_returns_no_chunks():
    assert chunk_text("   \n\t  ", doc_id="doc_empty", filename="empty.txt") == []


def test_file_hash_is_deterministic():
    h1 = compute_file_hash(b"hello world")
    h2 = compute_file_hash(b"hello world")
    h3 = compute_file_hash(b"hello world!")
    assert h1 == h2
    assert h1 != h3


def test_extract_text_rejects_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text_from_bytes("notes.docx", b"fake")


def test_evaluation_report_schema_bounds():
    report = EvaluationReport(
        faithfulness_score=0.75,
        hallucination_rate=0.25,
        claims=[
            ClaimVerdict(
                claim="The refund window is 14 days.",
                verdict="SUPPORTED",
                evidence_quote="Refunds are accepted within 14 days of delivery.",
                reason="Directly stated in context.",
            )
        ],
    )
    assert report.faithfulness_score == 0.75