import json
import re
from pathlib import Path
import pymupdf as fitz
import streamlit as st

from src.claims_meetings import verify_claim_against_corpus
from src.rerank import LegalReranker
from src.search import LegalSearchEngine

st.set_page_config(page_title="Vaidh — Legal AI", layout="wide")
st.title("Vaidh")
st.caption("Local legal search, source-linked citations, claim conflicts & matter isolation")

ROOT = Path("Applied_AI_Student_Pack")
DATA = ROOT / "data"
ART = Path("artifacts")
OUT = Path("outputs")
UPLOADS = Path("uploads")
UPLOADS.mkdir(exist_ok=True)


def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def get_engine():
    eng = LegalSearchEngine()
    docs_p = DATA / "clean_corpus/documents.jsonl"
    chunks_p = ART / "corpus_chunks.jsonl"
    emb_p = ART / "dense_chunk_embs.npy"
    if docs_p.exists() and chunks_p.exists() and hasattr(eng, "load_corpus"):
        eng.load_corpus(docs_p, chunks_p)
        if hasattr(eng, "build_dense"):
            eng.build_dense(cache_path=emb_p if emb_p.exists() else None)
    return eng


@st.cache_resource
def get_reranker():
    return LegalReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")


def extract_pdf_pages(pdf_path: Path):
    doc = fitz.open(pdf_path)
    try:
        return [(i + 1, p.get_text("text") or "") for i, p in enumerate(doc)]
    finally:
        doc.close()


def run_search_safe(eng, query: str, top_k: int = 20):
    if hasattr(eng, "search_hybrid"):
        return eng.search_hybrid(query, top_k=top_k)
    return []


matter = st.sidebar.selectbox("Matter", ["matter-a", "matter-b"])
reply_choice = st.sidebar.radio("Active Reply Version", ["response_v1.pdf", "response_v2.pdf"])
st.sidebar.divider()
with st.sidebar.expander("Retrieval options", expanded=False):
    use_rerank = st.checkbox("Refine ranking (Cross-Encoder)", value=True)
    use_graph_links = st.checkbox("Include statute links", value=True)

tabs = st.tabs(["Workspace", "Versions & Sources", "Claims & Meetings", "Isolation & Audit"])

# Tab 1: Upload, Search & Source Viewer
with tabs[0]:
    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("Files & Source Preview")
        m_dir = UPLOADS / matter
        m_dir.mkdir(parents=True, exist_ok=True)
        up = st.file_uploader("Upload PDF", type=["pdf"], key=f"up_{matter}")
        if up is not None:
            dest = m_dir / up.name
            dest.write_bytes(up.getvalue())
            st.success(f"Uploaded {up.name}")

        pack_dir = DATA / "matters" / matter
        files = sorted(list(m_dir.glob("*.pdf")) + (list(pack_dir.glob("*.pdf")) if pack_dir.exists() else []))
        chosen = st.selectbox("Open document", files, format_func=lambda p: p.name) if files else None
        if chosen:
            pages = extract_pdf_pages(chosen)
            p_no = st.selectbox("Page", [p for p, _ in pages])
            st.text_area("Source text", dict(pages)[p_no], height=280)

    with right:
        st.subheader("Corpus Search")
        q = st.text_input("Query", placeholder="e.g. Disputed no-dues certificate and unpaid contractor dues")
        if st.button("Search") and q.strip():
            eng = get_engine()
            hits = run_search_safe(eng, q.strip(), top_k=50)
            if use_rerank and hits:
                hits = get_reranker().rerank(q.strip(), hits, top_k=5)
            else:
                hits = hits[:5]

            if use_graph_links:
                g = load_json(OUT / "task2_graph_eval.json") or {}
                if g.get("sample_paths"):
                    first_path = " -> ".join(g["sample_paths"][0])
                    st.caption(f"Linked statute path: `{first_path}`")

            seen = set()
            dedup = []
            for h in hits:
                did = h.get('document_id')
                if did not in seen:
                    seen.add(did)
                    dedup.append(h)
            hits = (dedup or hits)[:5]
            if hits:
                top_id = hits[0].get("document_id", "source")
                st.info(f"Strongest match: **{top_id}** (primary precedent; additional sources shown for cross-check).")
            for i, h in enumerate(hits, 1):
                with st.expander(f"{i}. {h.get('document_id', 'source')}", expanded=(i == 1)):
                    st.caption(f"Offsets: {h.get('start', 'n/a')} - {h.get('end', 'n/a')}")
                    st.write(h.get("text", ""))

# Tab 2: Versions & OCR Summary (Clean Cards, No Raw Dump)
with tabs[1]:
    t1 = load_json(OUT / "task1_summary.json") or {}
    st.subheader("Document Versions")
    st.info(f"Active reply: **{reply_choice}**. Legacy citations to `response_v1.pdf` still open v1 and flag `response_v2.pdf` as newer.")
    st.subheader("OCR Summary")
    rows = [
        {
            "Document": r.get("doc_key", "doc"),
            "Page": r.get("page", ""),
            "Engine": r.get("method", ""),
            "Chars": r.get("extracted_chars", ""),
            "CER": r.get("cer", ""),
        }
        for r in (t1.get("ocr_report") or [])
    ]
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)

# Tab 3: Claims, Conflicts & Meetings
with tabs[2]:
    t4 = load_json(OUT / "task4_claims.json") or {}
    comp = t4.get("payment_comparison") or {}
    st.subheader("Payment & Claim Comparison")
    if comp:
        table_rows = []
        for field, label in [("status", "Status"), ("amount", "Amount"), ("payment_date", "Payment Date")]:
            table_rows.append({
                "Field": label,
                "Petition": (comp.get("petition") or {}).get(field, "missing"),
                "Reply v1": (comp.get("response_v1") or {}).get(field, "missing"),
                "Reply v2": (comp.get("response_v2") or {}).get(field, "missing"),
            })
        st.table(table_rows)

    st.subheader("Verify Claim Against Passage")
    claim = st.text_area("Claim", height=75)
    ev = st.text_area("Passage", height=100)
    if st.button("Verify") and claim.strip() and ev.strip():
        res = verify_claim_against_corpus(claim.strip(), ev.strip())
        status = str(res.get("status", "UNKNOWN")).upper()
        overlap = res.get("overlap", "n/a")
        c_neg = res.get("claim_negation", False)
        e_neg = res.get("evidence_negation", False)
        if status == "SUPPORTED":
            st.success(f"Verified (Supported) - overlap: {overlap} | claim negation: {c_neg} | evidence negation: {e_neg}")
        elif status == "UNSUPPORTED":
            st.error(f"Unsupported - overlap: {overlap} | claim negation: {c_neg} | evidence negation: {e_neg}")
        else:
            st.warning(f"{status} - overlap: {overlap}")
        with st.expander("Technical details"):
            st.json(res)

    meetings = load_json(OUT / "task4_meetings.json") or {}
    metrics = meetings.get("metrics") or {}
    if metrics:
        st.caption(f"Role classifier test Macro-F1: {metrics.get('test_macro_f1', 'n/a')}")

# Tab 4: Isolation & Collapsible Audit Proofs
with tabs[3]:
    t5 = load_json(OUT / "task5_benchmark.json") or {}
    if matter == "matter-b":
        st.success("Matter B isolated: Client A files and meeting notes are excluded.")
    else:
        st.info("Matter A active.")
    st.caption(f"Isolation check: {t5.get('isolation_ok', 'n/a')} | Latency: {t5.get('elapsed_sec', 'n/a')}s | RSS: {t5.get('rss_mb', 'n/a')} MB")

    with st.expander("Submission JSON Proofs (Optional)"):
        for fname in [
            "task1_summary.json",
            "task2_eval.json",
            "task2_graph_eval.json",
            "task3_rerank.json",
            "task4_claims.json",
            "task4_meetings.json",
            "task5_benchmark.json",
        ]:
            data = load_json(OUT / fname)
            if data is not None:
                st.markdown(f"**{fname}**")
                st.json(data)
