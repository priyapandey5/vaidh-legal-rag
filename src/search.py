import json
import re
from pathlib import Path
from typing import Any
import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
SEC_RE = re.compile(r"\b(?:Section|Article)\s+\d+[A-Za-z0-9\-]*\b", re.I)

def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]

class LegalSearchEngine:
    def __init__(self, embed_model: str = "BAAI/bge-small-en-v1.5") -> None:
        self.embed_model_name = embed_model
        self.chunks: list[dict[str, Any]] = []
        self.meta_by_doc: dict[str, dict[str, Any]] = {}
        self.bm25: BM25Okapi | None = None
        self.model: SentenceTransformer | None = None
        self.doc_embs: np.ndarray | None = None
        self.graph = nx.DiGraph()
        self.graph_edges_evidence: dict[tuple[str, str], str] = {}

    def load_corpus(self, documents_jsonl: Path, chunks_jsonl: Path) -> None:
        self.meta_by_doc = {}
        with documents_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                self.meta_by_doc[row["document_id"]] = {
                    "document_id": row["document_id"],
                    "court": row.get("court"),
                    "document_type": row.get("document_type"),
                    "decision_date": row.get("decision_date"),
                    "title": row.get("title", ""),
                }
        self.chunks = [json.loads(l) for l in chunks_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        tokenized = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized)

    def build_dense(self, cache_path: Path | None = None) -> None:
        if cache_path and cache_path.exists():
            self.doc_embs = np.load(cache_path)
            return
        self.model = SentenceTransformer(self.embed_model_name, device="cpu")
        texts = [c["text"][:1000] for c in self.chunks]
        embs = self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        self.doc_embs = np.asarray(embs, dtype=np.float32)
        if cache_path:
            np.save(cache_path, self.doc_embs)

    def _passes_filter(self, doc_id: str, filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        m = self.meta_by_doc.get(doc_id, {})
        court = filters.get("court")
        dtype = filters.get("document_type")
        if court and m.get("court") != court:
            return False
        if dtype and m.get("document_type") != dtype:
            return False
        return True

    def search_sparse(self, query: str, top_k: int = 20, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        assert self.bm25 is not None
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)
        out = []
        for idx in order:
            c = self.chunks[int(idx)]
            if not self._passes_filter(c["document_id"], filters):
                continue
            out.append({**c, "score": float(scores[int(idx)]), "rank": len(out) + 1})
            if len(out) >= top_k:
                break
        return out

    def search_dense(self, query: str, top_k: int = 20, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        assert self.doc_embs is not None
        if self.model is None:
            self.model = SentenceTransformer(self.embed_model_name, device="cpu")
        q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = self.doc_embs @ q_emb
        order = np.argsort(-scores)
        out = []
        for idx in order:
            c = self.chunks[int(idx)]
            if not self._passes_filter(c["document_id"], filters):
                continue
            out.append({**c, "score": float(scores[int(idx)]), "rank": len(out) + 1})
            if len(out) >= top_k:
                break
        return out

    def search_hybrid(self, query: str, top_k: int = 20, filters: dict[str, Any] | None = None, rrf_k: int = 60) -> list[dict[str, Any]]:
        sp = self.search_sparse(query, top_k=max(top_k * 2, 40), filters=filters)
        dn = self.search_dense(query, top_k=max(top_k * 2, 40), filters=filters)
        fused: dict[str, float] = {}
        by_id: dict[str, dict[str, Any]] = {}
        for item in sp:
            cid = item["chunk_id"]
            by_id[cid] = item
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + item["rank"])
        for item in dn:
            cid = item["chunk_id"]
            by_id[cid] = item
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + item["rank"])
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
        return [{**by_id[cid], "score": float(sc), "rank": i + 1} for i, (cid, sc) in enumerate(ranked)]
