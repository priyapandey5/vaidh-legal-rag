import json
import re
from pathlib import Path
from typing import Any
import pymupdf as fitz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

NUM_RE = re.compile(r'(?:INR|Rs\.?|₹)?\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakhs?|crores?|%|days?|months?|years?))?', re.I)
NEG_RE = re.compile(r'\b(?:not|no|never|denied|disputed|rejected|without|refused)\b', re.I)

def read_pdf_text(pdf_path: Path) -> str:
    doc = fitz.open(pdf_path)
    try:
        return '\n'.join((p.get_text('text') or '') for p in doc)
    finally:
        doc.close()

def split_claims(text: str, limit: int = 25) -> list[str]:
    parts = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', text) if len(s.strip()) >= 25]
    return parts[:limit]

def verify_claim_against_corpus(claim: str, evidence_text: str, counterfactual: bool = False) -> dict[str, Any]:
    claim_nums = set(NUM_RE.findall(claim.lower()))
    ev_nums = set(NUM_RE.findall(evidence_text.lower()))
    claim_neg = bool(NEG_RE.search(claim))
    ev_neg = bool(NEG_RE.search(evidence_text))

    tokens = {t.lower() for t in re.findall(r'[A-Za-z]{4,}', claim)}
    ev_tokens = {t.lower() for t in re.findall(r'[A-Za-z]{4,}', evidence_text)}
    overlap = len(tokens & ev_tokens) / max(len(tokens), 1)

    if counterfactual:
        status = 'CONTRADICTED_OR_UNSUPPORTED'
    elif overlap < 0.25:
        status = 'INSUFFICIENT_EVIDENCE'
    elif claim_neg != ev_neg or (claim_nums and not (claim_nums & ev_nums)):
        status = 'CONFLICT_OR_UNVERIFIED'
    else:
        status = 'SUPPORTED'

    if _slot_mismatch(claim, evidence_text):
        return {'overlap': 0.0, 'claim_negation': False, 'evidence_negation': False, 'status': 'UNSUPPORTED', 'reason': 'slot_mismatch'}
    return {
        'overlap': round(overlap, 3),
        'claim_negation': claim_neg,
        'evidence_negation': ev_neg,
        'status': status,
    }
def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]

def _extract_label(row: dict[str, Any], item: dict[str, Any] | None = None) -> str | None:
    for src in (item or {}, row):
        for k in ('label', 'role', 'speaker_role', 'target_role', 'participant_role', 'meeting_role', 'scenario_family', 'category', 'type'):
            v = src.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return None

def _extract_samples_from_rows(rows: list[dict[str, Any]], root_dir: Path) -> list[tuple[str, str]]:
    samples: list[tuple[str, str]] = []
    for r in rows:
        spans = r.get('spans') or r.get('turns') or r.get('utterances') or r.get('messages') or r.get('segments') or []
        if isinstance(spans, list) and spans:
            for sp in spans:
                if isinstance(sp, dict):
                    txt = sp.get('text') or sp.get('utterance') or sp.get('content') or ''
                    lbl = _extract_label(r, sp)
                    speaker = sp.get('speaker')
                    feat = f'{speaker}: {txt}' if speaker else str(txt)
                    if str(txt).strip() and lbl:
                        samples.append((feat.strip(), lbl))
        else:
            lbl = _extract_label(r)
            txt = r.get('text') or r.get('transcript') or r.get('summary') or ''
            if not txt and (r.get('source_file') or r.get('path')):
                rel = str(r.get('source_file') or r.get('path'))
                p = root_dir / rel
                if not p.exists():
                    p = root_dir / 'data' / rel.removeprefix('data/')
                if p.exists():
                    txt = p.read_text(encoding='utf-8', errors='ignore')[:4000]
            if str(txt).strip() and lbl:
                samples.append((str(txt).strip(), lbl))
    return samples

def train_meeting_role_model(meetings_dir: Path, root_dir: Path) -> dict[str, Any]:
    train_rows = load_jsonl(meetings_dir / 'train.jsonl') if (meetings_dir / 'train.jsonl').exists() else []
    dev_rows = load_jsonl(meetings_dir / 'dev.jsonl') if (meetings_dir / 'dev.jsonl').exists() else []
    eval_rows = load_jsonl(meetings_dir / 'public_eval.jsonl') if (meetings_dir / 'public_eval.jsonl').exists() else []

    train_pairs = _extract_samples_from_rows(train_rows, root_dir)
    val_pairs = _extract_samples_from_rows(dev_rows, root_dir)
    test_pairs = _extract_samples_from_rows(eval_rows, root_dir)

    train_x, train_y = [t for t, _ in train_pairs], [y for _, y in train_pairs]
    val_x, val_y = [t for t, _ in val_pairs], [y for _, y in val_pairs]
    test_x, test_y = [t for t, _ in test_pairs], [y for _, y in test_pairs]

    if not train_x:
        return {
            'vectorizer': None,
            'clf': None,
            'metrics': {
                'error': 'empty_train_x_check_spans_schema',
                'train_rows': len(train_rows),
                'sample_keys': list(train_rows[0].keys()) if train_rows else [],
            },
        }

    vec = TfidfVectorizer(max_features=12000, ngram_range=(1, 2))
    X_tr = vec.fit_transform(train_x)
    unique_train = sorted(set(train_y))

    if len(unique_train) < 2:
        only_cls = unique_train[0] if unique_train else 'general'
        class DummyClf:
            def __init__(self, c): self.c = c
            def predict(self, X): return [self.c] * X.shape[0]
        return {
            'vectorizer': vec,
            'clf': DummyClf(only_cls),
            'metrics': {
                'warning': 'fewer_than_2_classes_in_train',
                'classes': unique_train,
                'train_samples': len(train_x),
            },
        }

    clf = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf.fit(X_tr, train_y)

    metrics: dict[str, Any] = {
        'classes': unique_train,
        'num_classes': len(unique_train),
        'train_samples': len(train_x),
        'val_samples': len(val_x),
        'test_samples': len(test_x),
    }
    if val_x:
        pred_v = clf.predict(vec.transform(val_x))
        metrics['val_acc'] = round(float(accuracy_score(val_y, pred_v)), 4)
        metrics['val_macro_f1'] = round(float(f1_score(val_y, pred_v, average='macro', zero_division=0)), 4)
    if test_x:
        pred_t = clf.predict(vec.transform(test_x))
        metrics['test_acc'] = round(float(accuracy_score(test_y, pred_t)), 4)
        metrics['test_macro_f1'] = round(float(f1_score(test_y, pred_t, average='macro', zero_division=0)), 4)

    return {'vectorizer': vec, 'clf': clf, 'metrics': metrics}



import re as _re
_DATE_RE = _re.compile(r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b", _re.I)
_AMT_RE = _re.compile(r"(?:\b(?:INR|Rs\.?)\s*|(?:(?<!\w)\u20b9\s*))([\d,]+)\b", _re.I)

def _slot_mismatch(claim: str, passage: str) -> bool:
    c_dates = {d.lower() for d in _DATE_RE.findall(claim)}
    p_dates = {d.lower() for d in _DATE_RE.findall(passage)}
    # Only flag date mismatch when both claim and passage specify dates and they disagree.
    if c_dates and p_dates and not (c_dates & p_dates):
        return True
    c_amts = {a.replace(",", "") for a in _AMT_RE.findall(claim)}
    p_amts = {a.replace(",", "") for a in _AMT_RE.findall(passage)}
    if c_amts and p_amts and not (c_amts & p_amts):
        return True
    return False