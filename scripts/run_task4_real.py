import json
import re
from pathlib import Path
from typing import Any
import pymupdf as fitz

ROOT = Path("Applied_AI_Student_Pack")
DATA = ROOT / "data"
OUT = Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)

NUM_RE = re.compile(r"(?:INR|Rs\.?|₹)?\s*\d[\d,]*(?:\.\d+)?", re.I)
DATE_RE = re.compile(r"\b\d{1,2}\s+[A-Za-z]+\s+\d{4}\b|\b\d{4}-\d{2}-\d{2}\b")
NEG_RE = re.compile(r"\b(?:not|no|never|denied|disputed|rejected|without|refused)\b", re.I)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def read_pdf(path: Path) -> str:
    doc = fitz.open(path)
    try:
        raw = "\n".join((p.get_text("text") or "") for p in doc)
    finally:
        doc.close()
    # Normalize PDF line breaks so wrapped sentences stay intact
    return re.sub(r"\s+", " ", raw).strip()


def extract_payment_fields(text: str, role: str) -> dict[str, Any]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    low = text.lower()

    if role == "petition":
        status = "partially paid" if ("received only" in low or "remains unpaid" in low or "partial" in low) else "unclear"
        recv_sent = next((s for s in sents if "received only" in s.lower() or "inr 80,000" in s.lower()), "")
        m_amt = re.search(r"(?:INR|Rs\.?|₹)\s*\d[\d,]*(?:\.\d+)?", recv_sent, re.I)
        amount = m_amt.group(0) if m_amt else "missing"
        # Respect explicit missing date in petition
        payment_date = "missing" if "does not state the date" in low else (DATE_RE.findall(recv_sent)[0] if DATE_RE.findall(recv_sent) else "missing")
        matched = [s for s in sents if any(k in s.lower() for k in ("received only", "remains unpaid", "does not state the date"))]
    else:
        status = "fully paid" if ("completed in full" in low or "fully paid" in low or "paid in full" in low) else "unclear"
        paid_sent = next((s for s in sents if "it states that" in s.lower() or ("paid on" in s.lower() and "480,000" in s)), "")
        m_amt = re.search(r"(?:INR|Rs\.?|₹)\s*\d[\d,]*(?:\.\d+)?", paid_sent, re.I)
        amount = m_amt.group(0) if m_amt else "missing"
        m_dt = DATE_RE.findall(paid_sent)
        payment_date = m_dt[0] if m_dt else "missing"
        matched = [s for s in sents if any(k in s.lower() for k in ("completed in full", "it states that", "paid on"))]

    return {
        "status": status,
        "amount": amount,
        "payment_date": payment_date,
        "matched_sentences": matched[:3],
    }


def check_claim(statement: str, evidence: str) -> tuple[str, str]:
    if not evidence.strip():
        return "needs_review", "empty_evidence"
    st_low, ev_low = statement.lower(), evidence.lower()

    st_dates = set(DATE_RE.findall(statement))
    ev_dates = set(DATE_RE.findall(evidence))
    if st_dates and ev_dates and not (st_dates & ev_dates):
        return "unsupported", f"date_mismatch: claim={sorted(st_dates)} vs ev={sorted(ev_dates)}"

    st_nums = {re.sub(r"[^\d]", "", x) for x in NUM_RE.findall(statement) if re.sub(r"[^\d]", "", x)}
    ev_nums = {re.sub(r"[^\d]", "", x) for x in NUM_RE.findall(evidence) if re.sub(r"[^\d]", "", x)}
    if st_nums and ev_nums and not (st_nums & ev_nums):
        return "unsupported", f"amount_mismatch: claim={sorted(st_nums)} vs ev={sorted(ev_nums)}"

    st_toks = {t for t in re.findall(r"[a-z]{4,}", st_low)}
    ev_toks = {t for t in re.findall(r"[a-z]{4,}", ev_low)}
    overlap = len(st_toks & ev_toks) / max(len(st_toks), 1)
    if overlap < 0.2:
        return "needs_review", f"low_overlap={overlap:.2f}"

    if bool(NEG_RE.search(st_low)) != bool(NEG_RE.search(ev_low)):
        return "unsupported", "negation_mismatch"

    return "supported", f"overlap={overlap:.2f}_consistent"


def collect_text(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str) and obj.strip():
        out.append(obj.strip())
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in {"claim_id", "id", "reference_status", "expected_status", "status", "doc_id", "document_id"}:
                out.extend(collect_text(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(collect_text(item))
    return out


def main() -> None:
    pet_txt = read_pdf(DATA / "matters/matter-a/petition.pdf")
    v1_txt = read_pdf(DATA / "matters/matter-a/response_v1.pdf")
    v2_txt = read_pdf(DATA / "matters/matter-a/response_v2.pdf")

    comparison = {
        "petition": extract_payment_fields(pet_txt, "petition"),
        "response_v1": extract_payment_fields(v1_txt, "reply"),
        "response_v2": extract_payment_fields(v2_txt, "reply"),
    }

    claim_path = DATA / "references/claim_checks.jsonl"
    results, counts = [], {"supported": 0, "unsupported": 0, "needs_review": 0}
    correct = sup_total = sup_correct = unsup_total = unsup_wrong_accept = 0

    if claim_path.exists():
        for r in load_jsonl(claim_path):
            cid = r.get("claim_id") or r.get("id")
            stmt = r.get("statement") or r.get("claim") or ""
            ev_parts = [
                r.get("evidence_text"),
                r.get("cited_passage"),
                r.get("passage"),
                r.get("evidence"),
                r.get("quote"),
                r.get("text"),
            ]
            ev = " ".join(str(x) for x in ev_parts if isinstance(x, str) and x.strip())
            if not ev:
                extra = {k: v for k, v in r.items() if k not in {"claim_id", "id", "statement", "claim", "reference_status", "expected_status"}}
                ev = " ".join(collect_text(extra))

            expected_raw = str(r.get("reference_status") or r.get("expected_status") or "").lower()
            expected = "supported" if ("supported" in expected_raw and "unsupported" not in expected_raw) else "unsupported"

            pred, reason = check_claim(stmt, ev)
            counts[pred] += 1
            if expected == "supported":
                sup_total += 1
                if pred == "supported":
                    sup_correct += 1
                    correct += 1
            else:
                unsup_total += 1
                if pred == "unsupported":
                    correct += 1
                elif pred == "supported":
                    unsup_wrong_accept += 1

            results.append({
                "id": cid,
                "statement": stmt[:160],
                "predicted": pred,
                "expected": expected,
                "reason": reason,
            })

    v1_pay_sent = comparison["response_v1"]["matched_sentences"][-1] if comparison["response_v1"]["matched_sentences"] else v1_txt[:220]
    v2_pay_sent = comparison["response_v2"]["matched_sentences"][-1] if comparison["response_v2"]["matched_sentences"] else v2_txt[:220]
    fixed_stmt = "The reply says that INR 480,000 was paid on 28 March 2026."
    cf_v1_pred, cf_v1_reason = check_claim(fixed_stmt, v1_pay_sent)
    cf_v2_pred, cf_v2_reason = check_claim(fixed_stmt, v2_pay_sent)

    total = len(results)
    report = {
        "payment_comparison": comparison,
        "counterfactual_C03_C04": {
            "statement": fixed_stmt,
            "with_response_v1_evidence": {"pred": cf_v1_pred, "reason": cf_v1_reason, "evidence": v1_pay_sent},
            "with_response_v2_evidence": {"pred": cf_v2_pred, "reason": cf_v2_reason, "evidence": v2_pay_sent},
        },
        "total_claims": total,
        "accuracy": round(correct / total, 4) if total else None,
        "false_acceptance_rate": round(unsup_wrong_accept / unsup_total, 4) if unsup_total else None,
        "supported_accepted": f"{sup_correct}/{sup_total}",
        "decision_counts": counts,
        "checks": results,
    }
    (OUT / "task4_claims.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "payment_comparison": {k: {m: v[m] for m in ("status", "amount", "payment_date")} for k, v in comparison.items()},
        "counterfactual_C03_C04": {
            "v1": report["counterfactual_C03_C04"]["with_response_v1_evidence"]["pred"],
            "v2": report["counterfactual_C03_C04"]["with_response_v2_evidence"]["pred"],
            "v1_reason": cf_v1_reason,
            "v2_reason": cf_v2_reason,
        },
        "accuracy": report["accuracy"],
        "false_acceptance_rate": report["false_acceptance_rate"],
        "supported_accepted": report["supported_accepted"],
        "decision_counts": counts,
    }, indent=2))


if __name__ == "__main__":
    main()
