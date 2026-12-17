from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.evaluator import evaluate_faithfulness
from app.generator import generate_grounded_answer
from app.ingestion import chunk_text, compute_file_hash, extract_text_from_bytes
from app.retriever import delete_document, index_chunks, list_documents, retrieve

app = FastAPI(title="Local RAG Hallucination Auditor")
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)


@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        text = extract_text_from_bytes(file.filename or "upload.txt", raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    doc_id = compute_file_hash(raw)
    chunks = chunk_text(text, doc_id=doc_id, filename=file.filename or "upload.txt")
    indexed_count = index_chunks(chunks)
    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks_indexed": indexed_count,
    }


@app.post("/query")
def query_kb(req: QueryRequest):
    contexts = retrieve(req.question, top_k=req.top_k)
    answer = generate_grounded_answer(req.question, contexts)
    evaluation = evaluate_faithfulness(answer, contexts)
    return {
        "question": req.question,
        "answer": answer,
        "evaluation": evaluation,
        "retrieved_chunks": contexts,
    }


@app.get("/documents")
def get_documents():
    return {"documents": list_documents()}


@app.delete("/documents/{doc_id}")
def remove_document(doc_id: str):
    deleted = delete_document(doc_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {"doc_id": doc_id, "chunks_deleted": deleted}


@app.get("/", response_class=FileResponse)
def home():
    return FileResponse(STATIC_INDEX)