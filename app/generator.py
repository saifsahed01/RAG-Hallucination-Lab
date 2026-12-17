import ollama
from app.config import GEN_MODEL


def generate_grounded_answer(question: str, contexts: list[dict]) -> str:
    if not contexts:
        return "I could not find any relevant context in the uploaded documents to answer this question."

    context_block = "\n\n".join(
        f"[{c['chunk_id']}] (Source: {c['metadata']['filename']}, chunk {c['metadata']['chunk_index']})\n{c['text']}"
        for c in contexts
    )

    system_prompt = (
        "You are a precise knowledge assistant. Answer the user's question using ONLY "
        "the provided context blocks. Do not rely on external facts or assumptions. "
        "Cite supporting chunk IDs like [doc_c0] after claims. If the context does not "
        "contain enough information, explicitly state what is missing."
    )

    user_prompt = f"Context:\n{context_block}\n\nQuestion:\n{question}"

    response = ollama.chat(
        model=GEN_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.1},
    )
    return response.message.content.strip()