# Vaidh Technical Report

## 1. Architecture & System Overview
Vaidh combines a Streamlit workspace (Workspace, Versions & Sources, Claims & Meetings, Isolation & Audit) with local retrieval, cross-encoder reranking, GraphRAG statute linking, and deterministic slot-aware claim verification. Queries are scoped by active matter (matter-a, matter-b) and active reply version (response_v1.pdf, response_v2.pdf).

## 2. Retrieval & GraphRAG Evaluation
* Deduplication & Candidate Pool: Increasing candidate retrieval to top_k=50 before deduplication preserves diverse supporting precedents while keeping primary matches clear.
* Statute Linking (outputs/task2_graph_eval.json): Queries Q09, Q01, and Q02 yielded 14 graph docs, 101 nodes, and 118 edges across Section 3 and Section 32 statute paths.

## 3. Claim Verification & Counterfactual Analysis
* Slot-Mismatch Guard: Wired _slot_mismatch(claim, evidence_text) into verify_claim_against_corpus to catch conflicting dates and amounts while avoiding false conflicts when claims omit dates.
* Payment Comparison (outputs/task4_claims.json):
  * Petition: partially paid, INR 80,000, date missing
  * response_v1: fully paid, INR 480,000, 28 March 2026
  * response_v2: fully paid, INR 480,000, 30 March 2026
* Benchmark Metrics: Accuracy 0.7778, false acceptance rate 0.3333, supported accepted 3/3, counts supported: 5, unsupported: 4, needs_review: 0. Counterfactual C03/C04 flips cleanly from supported (v1) to unsupported (v2, date mismatch).

## 4. Matter Isolation, UX & Limitations
* Isolation & Footprint: Switching to matter-b excludes Client A files and meeting notes (Isolation check: True, latency 0.0761s, RSS 47.64 MB).
* UI Polish: Collapsed Technical details expanders by default, surfaced live GraphRAG paths, and kept role classifier reference telemetry (Macro-F1: 0.7513) unobtrusive.
* Limitations: Heuristic overlap and regex slot checks still face edge cases on paraphrased legal clauses and non-ASCII/Hindi statute headers; full NLI verification remains future work.
