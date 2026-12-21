import json
from pathlib import Path
from typing import Any
from src.rerank import LegalReranker
from src.search import LegalSearchEngine

ROOT = Path("Applied_AI_Student_Pack")
DATA = ROOT / "data"
ART = Path("artifacts")
OUT = Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)

def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

def collect_doc_ids(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in {"document_id", "doc_id", "source_document_id", "corpus_doc_id"} and isinstance(v, str) and v.strip():
                found.add(v.strip())
            else:
                found |= collect_doc_ids(v)
    elif isinstance(obj, list):
        for item in obj:
            found |= collect_doc_ids(item)
    return found

def score_docs(ranked_docs: list[str], refs: set[str], k: int = 5) -> tuple[float, float]:
    top_k = list(dict.fromkeys(ranked_docs))[:k]
    if not refs:
        return 0.0, 0.0
    recall = len(set(top_k) & refs) / len(refs)
    mrr = 0.0
    for idx, d in enumerate(top_k, 1):
        if d in refs:
            mrr = 1.0 / idx
            break
    return recall, mrr

def eval_rerank(engine: LegalSearchEngine, reranker: LegalReranker, queries: list[dict], refs_by_q: dict[str, set[str]], rrf_k: int = 60, pool_k: int = 20) -> dict[str, Any]:
    recalls, mrrs, rows = [], [], []
    for qrow in queries:
        qid = str(qrow.get("query_id") or qrow.get("qid") or qrow.get("id"))
        qtext = qrow.get("question") or qrow.get("query") or qrow.get("text") or ""
        raw_filters = {"court": qrow.get("court"), "document_type": qrow.get("document_type")}
        filters = {k: v for k, v in raw_filters.items() if v} or None

        pool = engine.search_hybrid(qtext, top_k=pool_k, filters=filters, rrf_k=rrf_k)
        reranked = reranker.rerank(qtext, pool, top_k=5)
        ranked_docs = [h["document_id"] for h in reranked]
        refs = refs_by_q.get(qid, set())
        rec, mrr = score_docs(ranked_docs, refs, k=5)
        recalls.append(rec)
        mrrs.append(mrr)
        rows.append({"qid": qid, "recall@5": round(rec, 4), "mrr@5": round(mrr, 4), "top1": ranked_docs[0] if ranked_docs else None})
    return {
        "rrf_k": rrf_k,
        "pool_k": pool_k,
        "mean_recall@5": round(sum(recalls) / max(len(recalls), 1), 4),
        "mean_mrr@5": round(sum(mrrs) / max(len(mrrs), 1), 4),
        "per_query": rows,
    }

def main() -> None:
    engine = LegalSearchEngine()
    engine.load_corpus(DATA / "clean_corpus/documents.jsonl", ART / "corpus_chunks.jsonl")
    engine.build_dense(cache_path=ART / "dense_chunk_embs.npy")

    queries = load_jsonl(DATA / "evaluation/retrieval_queries.jsonl")
    ref_rows = load_jsonl(DATA / "evaluation/retrieval_reference_passages.jsonl")
    refs_by_q: dict[str, set[str]] = {}
    for idx, r in enumerate(ref_rows):
        qid = r.get("query_id") or r.get("qid") or r.get("id") or (queries[idx].get("query_id") if idx < len(queries) else None)
        if qid:
            refs_by_q.setdefault(str(qid), set()).update(collect_doc_ids(r))

    splits_path = DATA / "splits.jsonl"
    splits_count = len(load_jsonl(splits_path)) if splits_path.exists() else 0

    reranker = LegalReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    run_1 = eval_rerank(engine, reranker, queries, refs_by_q, rrf_k=60, pool_k=20)
    run_2_ablation = eval_rerank(engine, reranker, queries, refs_by_q, rrf_k=20, pool_k=20)

    report = {
        "reranker_model": reranker.model_name,
        "splits_rows": splits_count,
        "run_1_frozen_rrf60": run_1,
        "run_2_ablation_rrf20": run_2_ablation,
    }
    (OUT / "task3_rerank.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "run_1_frozen_rrf60": {k: run_1[k] for k in ("mean_recall@5", "mean_mrr@5")},
        "run_2_ablation_rrf20": {k: run_2_ablation[k] for k in ("mean_recall@5", "mean_mrr@5")},
    }, indent=2))

if __name__ == "__main__":
    main()
