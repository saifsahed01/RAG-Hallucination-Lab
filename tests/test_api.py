from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)


def test_home_page_loads():
    res = client.get("/")
    assert res.status_code == 200
    assert "Local RAG Hallucination Auditor" in res.text


def test_ingest_rejects_bad_file_type():
    res = client.post(
        "/ingest",
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert res.status_code == 400


def test_delete_nonexistent_document_returns_404():
    res = client.delete("/documents/nonexistent_doc_id")
    assert res.status_code == 404