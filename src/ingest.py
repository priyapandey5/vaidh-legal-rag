import hashlib
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import pymupdf as fitz

AMOUNT_RE = re.compile(r"(?:INR|Rs\.?|₹)\s*[\d,]+(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:lakhs?|crores?)\b", re.I)
DATE_RE = re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b", re.I)
LAW_RE = re.compile(r"\b(?:Section|Article|Order|Rule)\s+\d+[A-Za-z0-9\-]*(?:\s*\([^)]+\))?\b", re.I)

@dataclass
class DocRecord:
    doc_id: str
    matter: str
    logical_key: str
    path: str
    sha256: str
    version: int
    supersedes_doc_id: str | None
    duplicate_of: str | None
    pages_extracted: dict[int, str]
    extraction_method: dict[int, str]
    entities: list[dict[str, Any]]
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def extract_pdf_pages(pdf_path: Path, pages_1based: list[int]) -> tuple[dict[int, str], dict[int, str]]:
    doc = fitz.open(pdf_path)
    texts: dict[int, str] = {}
    methods: dict[int, str] = {}
    try:
        for pno in pages_1based:
            idx = pno - 1
            if idx < 0 or idx >= len(doc):
                continue
            page = doc[idx]
            text = page.get_text("text") or ""
            if len(text.strip()) >= 25:
                texts[pno] = text
                methods[pno] = "native"
            else:
                texts[pno] = ""
                methods[pno] = "ocr_needed"
    finally:
        doc.close()
    return texts, methods

def extract_entities(text: str) -> list[dict[str, Any]]:
    ents: list[dict[str, Any]] = []
    for label, pattern in [("AMOUNT", AMOUNT_RE), ("DATE", DATE_RE), ("LAW_REF", LAW_RE)]:
        for m in pattern.finditer(text):
            start, end = m.span()
            ctx_start = max(0, start - 40)
            ctx_end = min(len(text), end + 40)
            context = text[ctx_start:ctx_end]
            ents.append({
                "label": label,
                "text": m.group(0),
                "start": start,
                "end": end,
                "has_negation_nearby": bool(re.search(r"\b(?:not|no|never|without|dispute|disputed)\b", context, re.I)),
            })
    return ents

class DocumentRegistry:
    def __init__(self) -> None:
        self.records: dict[str, DocRecord] = {}
        self.hash_to_doc_id: dict[str, str] = {}
        self.logical_latest: dict[tuple[str, str], str] = {}

    def ingest_pdf(
        self,
        doc_id: str,
        matter: str,
        logical_key: str,
        pdf_path: Path,
        pages_1based: list[int],
        supersedes_doc_id: str | None = None,
    ) -> DocRecord:
        raw = pdf_path.read_bytes()
        digest = sha256_bytes(raw)
        dup_of = self.hash_to_doc_id.get(digest)
        if dup_of is None:
            self.hash_to_doc_id[digest] = doc_id

        version = 1
        if supersedes_doc_id and supersedes_doc_id in self.records:
            version = self.records[supersedes_doc_id].version + 1

        pages_text, methods = extract_pdf_pages(pdf_path, pages_1based)
        joined = "\n".join(pages_text.values())
        entities = extract_entities(joined)

        rec = DocRecord(
            doc_id=doc_id,
            matter=matter,
            logical_key=logical_key,
            path=str(pdf_path),
            sha256=digest,
            version=version,
            supersedes_doc_id=supersedes_doc_id,
            duplicate_of=dup_of,
            pages_extracted=pages_text,
            extraction_method=methods,
            entities=entities,
        )
        self.records[doc_id] = rec
        self.logical_latest[(matter, logical_key)] = doc_id
        return rec

    def resolve_link(self, doc_id: str) -> dict[str, Any]:
        rec = self.records[doc_id]
        latest_id = self.logical_latest.get((rec.matter, rec.logical_key), doc_id)
        return {
            "requested_doc_id": doc_id,
            "opened_doc_id": doc_id,
            "version": rec.version,
            "has_newer_version": latest_id != doc_id,
            "latest_doc_id": latest_id,
            "duplicate_of": rec.duplicate_of,
        }

    def _logical_key_for(self, doc_id: str) -> str:
        rec = self.records[doc_id]
        for (m, k), v in self.logical_latest.items():
            if m == rec.matter and v == doc_id:
                return k
        return doc_id

def chunk_corpus_records(corpus_jsonl: Path, max_chars: int = 1200, overlap: int = 150) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    with corpus_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_id = row["document_id"]
            text = row["text"]
            start = 0
            idx = 0
            n = len(text)
            while start < n:
                end = min(n, start + max_chars)
                if end < n:
                    split_pos = text.rfind("\n\n", start, end)
                    if split_pos > start + max_chars // 2:
                        end = split_pos
                chunk_text = text[start:end]
                if chunk_text.strip():
                    chunks.append({
                        "chunk_id": f"{doc_id}::c{idx}",
                        "document_id": doc_id,
                        "start": start,
                        "end": end,
                        "text": chunk_text,
                    })
                    idx += 1
                if end >= n:
                    break
                start = max(end - overlap, start + 1)
    return chunks