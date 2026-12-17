import re
import chromadb
import ollama
from rank_bm25 import BM25Okapi
from app.config import CHROMA_PATH, COLLECTION_NAME, EMBED_MODEL

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _embed_texts(texts: list[str]) -> list[list[float]]:
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return response["embeddings"]


def index_chunks(chunks: list[dict]) -> int:
    if not chunks:
        return 0
    collection = _get_collection()
    texts = [c["document"] for c in chunks]
    embeddings = _embed_texts(texts)

    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[c["metadata"] for c in chunks],
    )
    return len(chunks)


def retrieve(query: str, top_k: int = 4, rrf_k: int = 60) -> list[dict]:
    collection = _get_collection()
    total_chunks = collection.count()
    if total_chunks == 0:
        return []

    candidate_k = min(max(top_k * 3, 10), total_chunks)

    query_embedding = _embed_texts([query])[0]
    vec_res = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    chunk_map: dict[str, dict] = {}
    vec_ranks: dict[str, int] = {}
    for rank, (cid, doc, meta, dist) in enumerate(
        zip(
            vec_res["ids"][0],
            vec_res["documents"][0],
            vec_res["metadatas"][0],
            vec_res["distances"][0],
        ),
        start=1,
    ):
        sim = round(max(0.0, 1.0 - float(dist)), 4)
        chunk_map[cid] = {
            "chunk_id": cid,
            "text": doc,
            "metadata": meta,
            "similarity": sim,
        }
        vec_ranks[cid] = rank

    all_items = collection.get(include=["documents", "metadatas"])
    all_ids = all_items["ids"]
    all_docs = all_items["documents"]
    all_metas = all_items["metadatas"]

    tokenized_corpus = [_tokenize(doc) for doc in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(_tokenize(query))

    bm25_ranked = sorted(
        zip(all_ids, all_docs, all_metas, bm25_scores),
        key=lambda x: x[3],
        reverse=True,
    )[:candidate_k]

    bm25_ranks: dict[str, int] = {}
    for rank, (cid, doc, meta, score) in enumerate(bm25_ranked, start=1):
        if score <= 0:
            continue
        bm25_ranks[cid] = rank
        if cid not in chunk_map:
            chunk_map[cid] = {
                "chunk_id": cid,
                "text": doc,
                "metadata": meta,
                "similarity": 0.0,
            }

    fused: list[dict] = []
    for cid, item in chunk_map.items():
        score = 0.0
        if cid in vec_ranks:
            score += 1.0 / (rrf_k + vec_ranks[cid])
        if cid in bm25_ranks:
            score += 1.0 / (rrf_k + bm25_ranks[cid])
        item["rrf_score"] = round(score, 5)
        item["vector_rank"] = vec_ranks.get(cid)
        item["bm25_rank"] = bm25_ranks.get(cid)
        fused.append(item)

    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return fused[:top_k]


def list_documents() -> list[dict]:
    collection = _get_collection()
    if collection.count() == 0:
        return []
    data = collection.get(include=["metadatas"])
    docs: dict[str, dict] = {}
    for meta in data["metadatas"]:
        did = meta["doc_id"]
        if did not in docs:
            docs[did] = {"doc_id": did, "filename": meta["filename"], "chunk_count": 0}
        docs[did]["chunk_count"] += 1
    return sorted(docs.values(), key=lambda d: d["filename"].lower())


def delete_document(doc_id: str) -> int:
    collection = _get_collection()
    existing = collection.get(where={"doc_id": doc_id}, include=[])
    ids = existing["ids"]
    if not ids:
        return 0
    collection.delete(ids=ids)
    return len(ids)