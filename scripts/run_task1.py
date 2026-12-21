import json
import re
from pathlib import Path
import pymupdf as fitz
from src.ingest import DocumentRegistry, chunk_corpus_records

ROOT = Path("Applied_AI_Student_Pack")
DATA = ROOT / "data"
OUT = Path("outputs")
ART = Path("artifacts")
OUT.mkdir(parents=True, exist_ok=True)
ART.mkdir(parents=True, exist_ok=True)

def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def cer(pred: str, ref: str) -> float:
    p, r = norm_text(pred), norm_text(ref)
    if not r:
        return 0.0 if not p else 1.0
    dp = list(range(len(p) + 1))
    for i, rc in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, pc in enumerate(p, 1):
            cur = dp[j]
            cost = 0 if rc == pc else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1] / len(r)

def try_ocr_page(pdf_path: Path, page_1based: int) -> tuple[str, str]:
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_1based - 1]
        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")
    finally:
        doc.close()

    try:
        from rapidocr_onnxruntime import RapidOCR
        import numpy as np
        from PIL import Image
        import io
        engine = RapidOCR()
        img = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
        result, _ = engine(img)
        if result:
            text = " ".join(item[1] for item in result)
            return text, "rapidocr_onnxruntime"
    except Exception:
        pass

    return "", "ocr_unavailable_install_rapidocr"

def main() -> None:
    req = json.loads((DATA / "required_inputs.json").read_text(encoding="utf-8"))
    reg = DocumentRegistry()

    public_specs = [
        ("en_contract", "shared", "contract_en", DATA / "raw_pdfs/statute-contract_source_en.pdf", [31], None),
        ("hi_contract", "shared", "contract_hi", DATA / "raw_pdfs/statute_contract_source_hi.pdf", [2], None),
        ("hi_contract_dup", "shared", "contract_hi", DATA / "raw_pdfs/statute_contract_source_hi_duplicate.pdf", [2], None),
        ("en_scan", "shared", "ocr_en", DATA / "raw_pdfs/controlled_ocr_en_scan.pdf", [1], None),
        ("hi_scan", "shared", "ocr_hi", DATA / "raw_pdfs/controlled_ocr_hi_scan.pdf", [1], None),
    ]
    for doc_id, matter, key, path, pages, sup in public_specs:
        if path.exists():
            reg.ingest_pdf(doc_id, matter, key, path, pages, sup)

    client_specs = [
        ("a_pet", "matter-a", "petition", DATA / "matters/matter-a/petition.pdf", [1], None),
        ("a_resp_v1", "matter-a", "reply", DATA / "matters/matter-a/response_v1.pdf", [1], None),
        ("a_resp_v2", "matter-a", "reply", DATA / "matters/matter-a/response_v2.pdf", [1], "a_resp_v1"),
        ("b_note", "matter-b", "note", DATA / "matters/matter-b/private_note.pdf", [1], None),
        ("b_resp", "matter-b", "reply", DATA / "matters/matter-b/response.pdf", [1], None),
    ]
    for doc_id, matter, key, path, pages, sup in client_specs:
        if path.exists():
            reg.ingest_pdf(doc_id, matter, key, path, pages, sup)

    ocr_gt_path = DATA / "references/ocr_ground_truth.jsonl"
    ocr_report = []
    if ocr_gt_path.exists():
        gt_rows = [json.loads(line) for line in ocr_gt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in gt_rows:
            rel_file = row.get("file_path") or row.get("path") or ""
            pdf_path = ROOT / rel_file if not rel_file.startswith("data/") else ROOT / rel_file
            page_no = int(row.get("page", 1))
            ref_text = row.get("reference_text") or row.get("text") or ""
            rec_key = "en_scan" if "en_scan" in str(pdf_path) else "hi_scan"
            extracted = "\n".join(reg.records[rec_key].pages_extracted.values()).strip() if rec_key in reg.records else ""
            method = "native"
            if not extracted and pdf_path.exists():
                extracted, method = try_ocr_page(pdf_path, page_no)
            ocr_report.append({
                "doc_key": rec_key,
                "page": page_no,
                "method": method,
                "cer": round(cer(extracted, ref_text), 4) if ref_text else None,
                "extracted_chars": len(extracted),
            })

    chunks = chunk_corpus_records(DATA / "clean_corpus/documents.jsonl")
    with (ART / "corpus_chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    summary = {
        "required_inputs_version": req.get("dataset_version"),
        "docs_ingested": len(reg.records),
        "hi_dup_of": reg.records["hi_contract_dup"].duplicate_of if "hi_contract_dup" in reg.records else None,
        "a_resp_v1_link": reg.resolve_link("a_resp_v1") if "a_resp_v1" in reg.records else None,
        "ocr_report": ocr_report,
        "corpus_chunks": len(chunks),
        "unique_corpus_docs_in_chunks": len({c["document_id"] for c in chunks}),
    }
    (OUT / "task1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()