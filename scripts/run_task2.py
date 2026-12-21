import json
from pathlib import Path
from typing import Any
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
    top_k: list[str] = []
    for d in ranked_docs:
        if d not in top_k:
            top_k.append(d)
        if len(top_k) == k:
            break
    if not refs:
        return 0.0, 0.0
    recall = len(set(top_k) & refs) / len(refs)
    mrr = 0.0
    for idx, d in enumerate(top_k, 1):
        if d in refs:
            mrr = 1.0 / idx
            break
    return recall, mrr

def main() -> None:
    engine = LegalSearchEngine()
    engine.load_corpus(DATA / "clean_corpus/documents.jsonl", ART / "corpus_chunks.jsonl")
    engine.build_dense(cache_path=ART / "dense_chunk_embs.npy")

    queries = load_jsonl(DATA / "evaluation/retrieval_queries.jsonl")
    ref_rows = load_jsonl(DATA / "evaluation/retrieval_reference_passages.jsonl")

    refs_by_q: dict[str, set[str]] = {}
    for idx, r in enumerate(ref_rows):
        qid = r.get("query_id") or r.get("qid") or r.get("id") or (queries[idx].get("query_id") if idx < len(queries) else None)
        doc_ids = collect_doc_ids(r)
        if qid:
            refs_by_q.setdefault(str(qid), set()).update(doc_ids)

    print("Parsed refs per query:", {k: sorted(v) for k, v in refs_by_q.items()})

    methods = {"sparse": engine.search_sparse, "dense": engine.search_dense, "hybrid": engine.search_hybrid}
    summary: dict[str, Any] = {
        "total_records": len(engine.meta_by_doc),
        "total_chunks": len(engine.chunks),
        "parsed_refs_count": sum(len(v) for v in refs_by_q.values()),
        "methods": {},
    }

    for name, fn in methods.items():
        recalls, mrrs, per_q = [], [], []
        for qrow in queries:
            qid = str(qrow.get("query_id") or qrow.get("qid") or qrow.get("id"))
            qtext = qrow.get("question") or qrow.get("query") or qrow.get("text") or ""
            raw_filters = {"court": qrow.get("court"), "document_type": qrow.get("document_type")}
            filters = {k: v for k, v in raw_filters.items() if v} or None

            hits = fn(qtext, top_k=20, filters=filters)
            ranked_docs = [h["document_id"] for h in hits]
            refs = refs_by_q.get(qid, set())
            rec, mrr = score_docs(ranked_docs, refs, k=5)
            recalls.append(rec)
            mrrs.append(mrr)
            per_q.append({
                "qid": qid,
                "refs": sorted(refs),
                "recall@5": round(rec, 4),
                "mrr@5": round(mrr, 4),
                "top5": list(dict.fromkeys(ranked_docs))[:5],
            })
        summary["methods"][name] = {
            "mean_recall@5": round(sum(recalls) / max(len(recalls), 1), 4),
            "mean_mrr@5": round(sum(mrrs) / max(len(mrrs), 1), 4),
            "per_query": per_q,
        }

    (OUT / "task2_eval.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {m: v[m] for m in ("mean_recall@5", "mean_mrr@5")} for k, v in summary["methods"].items()}, indent=2))

if __name__ == "__main__":
    main()
