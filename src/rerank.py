import json
from pathlib import Path
from typing import Any
from sentence_transformers import CrossEncoder

class LegalReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self.model = CrossEncoder(model_name, device="cpu")

    def rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        if not candidates:
            return []
        pairs = [(query, c["text"][:800]) for c in candidates]
        scores = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        rescored = []
        for c, s in zip(candidates, scores):
            item = dict(c)
            item["rerank_score"] = float(s)
            rescored.append(item)
        rescored.sort(key=lambda x: -x["rerank_score"])
        for i, item in enumerate(rescored[:top_k], 1):
            item["rerank_rank"] = i
        return rescored[:top_k]
