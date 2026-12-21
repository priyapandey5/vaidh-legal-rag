# Vaidh ? Local Legal Search, Source-Linked Citations, Claim Conflicts & Matter Isolation

Vaidh is a local-first legal research and verification workspace built in Python and Streamlit. It supports matter-scoped document search, cross-encoder reranking, GraphRAG statute linking, versioned response comparison (response_v1.pdf vs response_v2.pdf), slot-aware claim verification, and strict matter isolation.

## Environment Setup (Windows / PowerShell)

    cd "C:\Users\priaa\OneDrive\Desktop\Applied_AI_Student_Pack(5)"
    C:\venvs\vaidh_venv\Scripts\Activate.ps1
    python -m py_compile app.py src/claims_meetings.py

## Run Evaluations

    python -m scripts.run_graph_eval
    python -m scripts.run_task4_real

## Run Streamlit App

    streamlit run app.py

## Key Verified Outputs

* GraphRAG (outputs/task2_graph_eval.json): Q09, Q01, Q02 ? 14 graph docs, 101 nodes, 118 edges (Section 3, Section 32 statute paths).
* Claim Verification (outputs/task4_claims.json): Accuracy 0.7778 (3/3 supported accepted, 5 supported, 4 unsupported, 0 needs review), counterfactual C03/C04 (v1 -> supported, v2 -> unsupported via date mismatch).
* Matter Isolation (Isolation & Audit): matter-b isolates Client A files and meeting notes (Isolation check: True, latency 0.0761s, RSS 47.64 MB).
* Role Classifier Reference: Test Macro-F1 0.7513.

## Packaging Exclusions

Exclude vaidh_venv/, .env, API keys, __pycache__/, .git/, and any private/unapproved documents before creating the submission ZIP.
