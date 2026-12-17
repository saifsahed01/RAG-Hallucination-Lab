import json
from typing import Literal
from pydantic import BaseModel, Field
import ollama
from app.config import GEN_MODEL


class ClaimVerdict(BaseModel):
    claim: str = Field(description="A single factual statement from the answer.")
    verdict: Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
    evidence_quote: str = Field(
        description="Single shortest supporting phrase or sentence from context, or empty string."
    )
    reason: str = Field(description="Brief explanation of why the verdict was assigned.")


class EvaluationReport(BaseModel):
    faithfulness_score: float = Field(
        ge=0.0, le=1.0, description="Ratio of supported claims (partial counts as 0.5)."
    )
    hallucination_rate: float = Field(
        ge=0.0, le=1.0, description="Fraction of claims marked UNSUPPORTED."
    )
    claims: list[ClaimVerdict]


def _clamp_ratio(val: object, fallback: float = 0.0) -> float:
    try:
        num = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return fallback
    if num > 1.0:
        num = num / 100.0 if num <= 100.0 else 1.0
    return max(0.0, min(1.0, num))


def evaluate_faithfulness(answer: str, contexts: list[dict]) -> dict:
    if not contexts:
        return {
            "faithfulness_score": 0.0,
            "hallucination_rate": 1.0,
            "claims": [],
        }

    joined_context = "\n\n".join(
        f"[{c['chunk_id']}]: {c['text']}" for c in contexts
    )

    prompt = f"""You are a strict RAG faithfulness auditor.
Extract ONLY factual claims explicitly stated in the ANSWER below. Do NOT extract facts from the CONTEXT that are not present in the ANSWER.

Evaluate each extracted claim strictly against the CONTEXT:
- SUPPORTED: Directly entailed by the CONTEXT. This INCLUDES honest meta-claims saying the context does not mention something, provided that topic is truly absent from the CONTEXT.
- PARTIALLY_SUPPORTED: Partly backed by CONTEXT, or slightly extrapolated.
- UNSUPPORTED: Fabricated, contradicted by CONTEXT, or relying on outside knowledge.

Return valid JSON matching the schema, with faithfulness_score and hallucination_rate in [0.0, 1.0].

CONTEXT:
{joined_context}

ANSWER:
{answer}
"""

    response = ollama.chat(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=EvaluationReport.model_json_schema(),
        options={"temperature": 0.0},
    )

    raw_data = json.loads(response.message.content)
    if isinstance(raw_data, dict):
        raw_data["faithfulness_score"] = _clamp_ratio(raw_data.get("faithfulness_score"), 0.0)
        raw_data["hallucination_rate"] = _clamp_ratio(raw_data.get("hallucination_rate"), 0.0)

    parsed = EvaluationReport.model_validate(raw_data)

    total = len(parsed.claims)
    if total == 0:
        return {"faithfulness_score": 1.0, "hallucination_rate": 0.0, "claims": []}

    weighted_support = sum(
        1.0 if c.verdict == "SUPPORTED" else (0.5 if c.verdict == "PARTIALLY_SUPPORTED" else 0.0)
        for c in parsed.claims
    )
    unsupported_count = sum(1 for c in parsed.claims if c.verdict == "UNSUPPORTED")

    return {
        "faithfulness_score": round(weighted_support / total, 3),
        "hallucination_rate": round(unsupported_count / total, 3),
        "claims": [c.model_dump() for c in parsed.claims],
    }