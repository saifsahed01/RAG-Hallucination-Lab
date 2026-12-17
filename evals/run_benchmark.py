import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from app.evaluator import evaluate_faithfulness
from app.generator import generate_grounded_answer
from app.retriever import retrieve

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = BASE_DIR / "evals" / "golden_qa.json"
RUNS_DIR = BASE_DIR / "evals" / "runs"


def run_suite(dataset_path: Path = DEFAULT_DATASET) -> dict:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    rows: list[dict] = []
    for case in cases:
        top_k = int(case.get("top_k", 4))
        question = case["question"]
        q_type = case.get("type", "in_scope")

        t0 = time.perf_counter()
        contexts = retrieve(question, top_k=top_k)
        t_ret = time.perf_counter()

        answer = generate_grounded_answer(question, contexts)
        t_gen = time.perf_counter()

        evaluation = evaluate_faithfulness(answer, contexts)
        t_eval = time.perf_counter()

        ret_ms = round((t_ret - t0) * 1000, 1)
        gen_ms = round((t_gen - t_ret) * 1000, 1)
        eval_ms = round((t_eval - t_gen) * 1000, 1)
        total_ms = round((t_eval - t0) * 1000, 1)

        faith = float(evaluation.get("faithfulness_score", 0.0))
        hallu = float(evaluation.get("hallucination_rate", 0.0))
        claims = evaluation.get("claims", [])
        unsupported_claims = [c["claim"] for c in claims if c.get("verdict") == "UNSUPPORTED"]

        rows.append({
            "id": case["id"],
            "type": q_type,
            "question": question,
            "top_k": top_k,
            "chunks_retrieved": len(contexts),
            "faithfulness_score": faith,
            "hallucination_rate": hallu,
            "claims_total": len(claims),
            "unsupported_count": len(unsupported_claims),
            "retrieval_ms": ret_ms,
            "generation_ms": gen_ms,
            "evaluation_ms": eval_ms,
            "total_ms": total_ms,
            "answer": answer,
            "unsupported_claims": unsupported_claims,
        })

    n = len(rows) or 1
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(rows),
        "mean_faithfulness": round(sum(r["faithfulness_score"] for r in rows) / n, 3),
        "mean_hallucination_rate": round(sum(r["hallucination_rate"] for r in rows) / n, 3),
        "mean_total_ms": round(sum(r["total_ms"] for r in rows) / n, 1),
        "mean_generation_ms": round(sum(r["generation_ms"] for r in rows) / n, 1),
        "mean_evaluation_ms": round(sum(r["evaluation_ms"] for r in rows) / n, 1),
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = RUNS_DIR / f"benchmark_{stamp}.json"
    csv_path = RUNS_DIR / f"benchmark_{stamp}.csv"

    payload = {"summary": summary, "results": rows}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fieldnames = [
        "id", "type", "top_k", "chunks_retrieved",
        "faithfulness_score", "hallucination_rate",
        "claims_total", "unsupported_count",
        "retrieval_ms", "generation_ms", "evaluation_ms", "total_ms",
        "question",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== RAG BENCHMARK RESULTS ===")
    print(f"{'Case ID':<24} {'Type':<14} {'Faith':>6} {'Hallu':>6} {'Total(ms)':>10}")
    print("-" * 68)
    for r in rows:
        print(
            f"{r['id']:<24} {r['type']:<14} "
            f"{r['faithfulness_score']:>6.3f} {r['hallucination_rate']:>6.3f} {r['total_ms']:>10.1f}"
        )
    print("-" * 68)
    print(
        f"Mean Faithfulness: {summary['mean_faithfulness']:.3f} | "
        f"Mean Hallucination: {summary['mean_hallucination_rate']:.3f} | "
        f"Mean Latency: {summary['mean_total_ms']:.1f} ms"
    )
    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}\n")

    return payload


if __name__ == "__main__":
    run_suite()