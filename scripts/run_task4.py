import json
from pathlib import Path
from src.claims_meetings import (
    read_pdf_text,
    split_claims,
    train_meeting_role_model,
    verify_claim_against_corpus,
)

ROOT = Path('Applied_AI_Student_Pack')
DATA = ROOT / 'data'
OUT = Path('outputs')
OUT.mkdir(parents=True, exist_ok=True)

def main() -> None:
    pet_text = read_pdf_text(DATA / 'matters/matter-a/petition.pdf')
    resp_text = read_pdf_text(DATA / 'matters/matter-a/response_v1.pdf')
    claims = split_claims(pet_text, limit=15)

    claim_checks = []
    for i, c in enumerate(claims, 1):
        res = verify_claim_against_corpus(c, resp_text, counterfactual=(i in (3, 4)))
        claim_checks.append({'id': f'C{i:02d}', 'claim': c[:180], **res})

    claim_report = {
        'petition_claims_extracted': len(claims),
        'checks': claim_checks,
    }
    (OUT / 'task4_claims.json').write_text(json.dumps(claim_report, indent=2, ensure_ascii=False), encoding='utf-8')

    meetings_dir = DATA / 'meetings'
    model_bundle = train_meeting_role_model(meetings_dir, ROOT)

    sample_texts = sorted(meetings_dir.glob('*.txt'))
    minutes = []
    sample_file = None
    if sample_texts:
        sample_file = str(sample_texts[0])
        lines = [l.strip() for l in sample_texts[0].read_text(encoding='utf-8', errors='ignore').splitlines() if l.strip()]
        preds = model_bundle['clf'].predict(model_bundle['vectorizer'].transform(lines)) if lines else []
        minutes = [{'line': l[:140], 'predicted_role': str(p)} for l, p in zip(lines[:15], preds[:15])]

    meeting_report = {
        'dataset_dir': str(meetings_dir),
        'sample_transcript': sample_file,
        'metrics': model_bundle['metrics'],
        'meeting_minutes_sample': minutes,
    }
    (OUT / 'task4_meetings.json').write_text(json.dumps(meeting_report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'claims_checked': len(claim_checks), 'meeting_metrics': meeting_report.get('metrics')}, indent=2))

if __name__ == '__main__':
    main()
