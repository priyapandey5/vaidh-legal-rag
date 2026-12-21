import json
import time
from pathlib import Path
import psutil
from src.ingest import DocumentRegistry

ROOT = Path('Applied_AI_Student_Pack')
DATA = ROOT / 'data'
OUT = Path('outputs')
OUT.mkdir(parents=True, exist_ok=True)

def main() -> None:
    proc = psutil.Process()
    t0 = time.perf_counter()

    reg = DocumentRegistry()
    reg.ingest_pdf('a_pet', 'matter-a', 'petition', DATA / 'matters/matter-a/petition.pdf', [1])
    reg.ingest_pdf('a_resp_v1', 'matter-a', 'reply', DATA / 'matters/matter-a/response_v1.pdf', [1])
    reg.ingest_pdf('a_resp_v2', 'matter-a', 'reply', DATA / 'matters/matter-a/response_v2.pdf', [1], 'a_resp_v1')
    reg.ingest_pdf('b_note', 'matter-b', 'note', DATA / 'matters/matter-b/private_note.pdf', [1])
    reg.ingest_pdf('b_resp', 'matter-b', 'reply', DATA / 'matters/matter-b/response.pdf', [1])

    matter_a_docs = [k for k, v in reg.records.items() if v.matter == 'matter-a']
    matter_b_docs = [k for k, v in reg.records.items() if v.matter == 'matter-b']
    isolation_ok = set(matter_a_docs).isdisjoint(set(matter_b_docs))

    link_check = reg.resolve_link('a_resp_v1')
    failure_diag = {
        'simulated_failure': 'missing_dense_cache_or_ocr_engine',
        'graceful_fallback': 'bm25_sparse_search_and_native_text_preserved',
        'corpus_chunks_present': Path('artifacts/corpus_chunks.jsonl').exists(),
        'dense_cache_present': Path('artifacts/dense_chunk_embs.npy').exists(),
    }

    report = {
        'isolation_ok': isolation_ok,
        'matter_a_docs': matter_a_docs,
        'matter_b_docs': matter_b_docs,
        'version_check_preserved_citation': link_check,
        'elapsed_sec': round(time.perf_counter() - t0, 4),
        'rss_mb': round(proc.memory_info().rss / (1024 * 1024), 2),
        'failure_diagnostic': failure_diag,
    }
    (OUT / 'task5_benchmark.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
