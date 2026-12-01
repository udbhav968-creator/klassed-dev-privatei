# Pull Request & Handoff Guide — Merging `combined/ml-dev` into `btw-itz-saksham/Klassed-neet-adaptive-engine:main`

**Author:** Udbhav Yadav (ML Engineer Intern)  
**Source Branch:** `udbhav968-creator/klassed-dev-privatei` → `combined/ml-dev` / `pr/ml-full-platform-integration`  
**Target Branch:** `btw-itz-saksham/Klassed-neet-adaptive-engine` → `main` (`0d2834b`)  
**Merge Conflict Status:** Verified **0 merge conflicts** via `git merge-tree --write-tree 0d2834b HEAD` (`exit 0`).

---

## 1. Copy-Paste GitHub PR Description

### Summary
Integrates the complete, audited Klassed ML & Deep Learning adaptive engine (`ml/` + `backend/` ML adapters + `frontend/` ML screens + Colab T4 GPU benchmarks) cleanly on top of `main` (`0d2834b`), preserving all existing auth, onboarding, 180-minute CBT timer, idempotent `ExamSubmission`, and analytics flows with **zero breaking schema changes** and **zero merge conflicts**.

### Key Capabilities Added
1. **Adaptive Difficulty Step-Down (`advanced → medium → basic`) & Unseen-First Selection:**
   - Immediate step-down on 2 misses (`backend/app/state_machine.py`) and unseen-first Full CBT generation (`backend/app/paper_generator.py`).
   - Re-seeded `backend/klassed.db` from the balanced 2,400-PYQ bank (`2,350` Qs across `64` topics; `basic: 588`, `medium: 1,137`, `advanced: 625`; `58` chapters with all 3 tiers).
   - Resolved `Thermodynamics` cross-subject collision into `Thermodynamics (Physics)` (22 Qs) and `Thermodynamics (Chemistry)` (21 Qs).
2. **Post-Attempt & Dashboard AIR Estimate + AI Study Plan + NCERT Socratic Hints + Live Analytics:**
   - Post-exam and Dashboard `AirEstimatePanel.tsx` (`Full NEET` vs `NMC Reduced` syllabus toggle, raw `+4/-1` + equated marks, 2024–2026 cut-off scenarios, honest reliability banner, one-click `"Practice →"` on weak chapters).
   - Post-exam expandable **AI NCERT Hint & Trap Analysis** (`EN / हिंदी` toggle) on every incorrect question (`GET /students/{id}/remediation/{qid}`).
   - Dashboard **AI Study Plan & DINA 8-Skill Panel** (`StudyPlanPanel.tsx`) and post-exam **Speed, Question-Type & Behavior Breakdown** (`ExamTelemetryPanel.tsx`).
   - Replaced placeholder Settings tab with live `SettingsPage.tsx` (Profile + live ML Provenance & Calibration) and wired `AnalyticsPage.tsx` in `App.tsx` with live `GET /students/{id}/test_sessions` history and `Correct`/`Incorrect` review badges.
3. **Full Behavioral Telemetry, Causal Serve-Time Propensity Logging & MLOps Monitoring:**
   - Frontend captures `time_spent_ms`, `was_visited`, `visit_count`, `answer_changes`, `marked_for_review` on every answered and skipped question into existing `ExamSubmission.responses` JSON (no migrations required).
   - Additive `serving_logs` table logs `predicted_p_correct`, `student_theta_at_serve`, `propensity_score`, deterministic 50/50 `policy_arm`, and `model_version` across `/adaptive_paper`, `/topic_paper`, and `/next_paper`, matched via strict causal temporal matching (`match_serving_log_causal`).
   - New endpoints: `/students/{id}/telemetry`, `/students/{id}/test_sessions`, `/students/{id}/ml_diagnostics`, `/students/{id}/remediation/{qid}`, `POST /ml/classify_question`, `/mlops/live_calibration`, `/mlops/cache_stats`, `/mlops/taxonomy_benchmark`, `/mlops/deep_taxonomy_benchmark`, `/mlops/gpu_benchmarks`, `/mlops/model_provenance`.
   - Production retraining bridge: `backend/app/export_attempts_for_ml.py` exports live DB attempts + telemetry + propensities directly into `ml/data/training/student_attempts.csv`.
4. **3-Stage Real-Data Classical + Deep Hierarchical Taxonomy & Colab T4 GPU Benchmarks (COMPLETED):**
   - **Classical Hierarchical v2 (`backend/app/hierarchical_taxonomy.py`):** Lifts Chemistry ≥90%-precision chapter coverage from `0.00% → 13.49%` (`27.21%` paper-grouped), Physics `44.08% → 52.31%`, Biology `9.78% → 19.93%` (`341` quarantined samples safely rescued), Subtopic Top-1 `73.95%` / Top-3 `98.23%`; live API `POST /ml/classify_question` (`~31 ms` warm).
   - **PyTorch Multi-Task `HierarchicalNEETNet` (`backend/app/deep_hierarchical_taxonomy.py`):** Trained on `12,279` deduplicated real NEET questions (paper-grouped) across `3` Subjects → `65` Chapters → `232` Subtopics: Subject `85.3%` (`0.015` ECE), Chapter Top-1 `58.6%` / Top-3 `80.9%` (cascade Top-1 `47.9%`) (`Phy 86.4%`), Subtopic **`76.9%` Top-1 / `98.85%` Top-3** (`+3.1%` over classical), pure-NumPy parity `4.80e-6`.
   - **Colab T4 GPU Results (`torch 2.14.1+cu130`, integrated live at `GET /mlops/gpu_benchmarks`):**
     - `BAAI/bge-m3`: Lifted Chemistry ≥90%-precision coverage to **`21.03%`** (`90.57%` precision, `83.5%` Top-3), Physics Top-3 **`90.53%`**, Stage-3 Subtopic Top-3 **`98.81%`**.
     - GPU `TextCNN + PYQ pseudo`: **`82.42%` Acc / `0.7765` Macro-F1** (`+2.21%` F1 over `v2.1` on clean rows, where v2.1 = `0.754`; **did not pass the promotion gate**: log-loss worse); `Ensemble(v2.1 + TextCNN)` lowered clean-row log-loss to **`0.4531`** (`-0.034`; **not promoted**: 2 of the 3 required fold wins); Chapter `Ensemble(SVM + TextCNN + SparseMLP)` lifted Macro-F1 `+2.96%` (`0.5192 → 0.5488`).
     - GPU `GRU-KT` exported to `kt_gru_weights.npz` with **`1.82e-7`** Torch-vs-NumPy parity across `22,500` predictions.
     - Honestly proved 512-token dense encoders (`multilingual-e5-small` `23.3%`, `bge-small-en-v1.5` `26.8%`) underperform production TF-IDF+LSA (`34.9%`) on long chapter docs due to 512-token truncation.
   - **NCERT Socratic RAG v2 (`backend/app/ncert_rag_v2.py`, live at `GET /mlops/rag_v2_benchmark`):** Zero-leakage Dual Word+Char TF-IDF + Centroid + LinearSVC + PYQ-kNN fusion evaluated on the exact `9,264` unseen held-out NEET questions: passed the `+2%` blind gate (`37.20%` Q-only, `40.24%` Q+options) and jumped to **`42.94%` Top-1 (`+8.03%`) / `64.84%` Top-3 (`+11.40%`)** in live subject-conditioned mode (`1.42 ms/query`).
   - Flagged `25` high-confidence cross-subject PYQ mislabels (`CHEM_091..100`) exported for content-team cleanup in `docs/pyq_mislabel_audit_25_items.csv` & `docs/ML_ERROR_ANALYSIS_AND_PRODUCTION_AUDIT.md`.

### Post-Audit Fixes (1 Dec 2026, on top of `d25f00e`)
| Audit finding | Fix |
| --- | --- |
| AIR shown as a single, very pessimistic rank mid-range (50% correct -> AIR ~17 lakh) | `air_estimator.py`: when the difficulty-label assumptions disagree by more than 40 marks, `display.mode = "range_only"`; the panel shows the rank and marks range with a low-confidence note instead of one number |
| Answers accepted for student IDs that do not exist | `/submit_attempt` and `/papers/submit` return 404 |
| A chapter could jump basic -> advanced inside one paper (medium skipped) | A topic climbs at most one tier per paper submission (`MAX_TIER_STEPS_UP_PER_SUBMISSION = 1`) |
| Failing hard questions dropped a chapter straight to basic (medium skipped) | A topic also drops at most one tier per paper (`MAX_TIER_STEPS_DOWN_PER_SUBMISSION = 1`): hard fail -> medium next paper, medium fail -> basic |
| Anyone could read or write any student's data with no token | Signup/login return a signed `access_token`; `/students/{id}/*` and `/submit_attempt` need that student's own `Authorization: Bearer` token (401 otherwise). Set `KLASSED_AUTH_SECRET` in production |
| Topic-wise practice served the same mix after a failed test | Remedial mix (90% basic) when the last 5-10 answers in that topic are at or below 40% correct |
| 3 served models missing from provenance | `taxonomy_v2`, `deep_taxonomy`, `ncert_rag_v2` added (26 models, 0 issues) |
| ML suite 38 failed on a different zlib | Compares `.npz` contents, not compressed bytes; no artifact or hash changed |
| Deprecated `@app.on_event("startup")` | FastAPI lifespan handler |
| Database shipped with 2 student accounts (email + password hash) | Student rows removed from `backend/klassed.db`; questions and topics unchanged. The old file is still in git history |
| Self-assigned scores (94/100, 98/100 ...) in the reports | Removed; model table shows promotion status instead |
| Duplicate copies of the 4 handoff reports | Single copy kept in `docs/saksham/` |


### Verification Evidence (`100 / 100` Automated Tests Green)
- `ml/`: **50 / 50** standalone ML + Deep Learning suites PASSED (including `ml_suite_15` zero-comments gate & `ml_suite_46..50` against integrated T4 GPU artifacts); **21 / 21** Core SHA-256 artifacts VERIFIED (`1,860 ms < 2,500 ms` SLA); **16 / 16** Extension/GPU artifacts VERIFIED; `model_provenance` **26/26 models, 0 issues**.
- `backend/`: **11 / 11** adaptive IRT tests + **6 / 6** ML integration tests (incl. 503 guard) + **10 / 10** E2E Saksham↔ML tests + **5 / 5** Auth, Classical & Deep/GPU Taxonomy, QA Adversarial (`422`/all-skipped lifecycle), and 30-request Concurrency SLA (`0` errors, `110x` cache speedup, `p95 = 166.8 ms`) tests PASSED (**32 / 32**) + **10 / 10** post-audit regression tests (`test_audit_fixes.py`) = **42 / 42**.
- `frontend/`: **8 / 8** Vitest + React Testing Library DOM tests PASSED (`609 ms`, incl. `AnalyticsPage` live `/test_sessions`) + `npm run build` (`tsc && vite build`) **0 errors (`54` modules)**.
- **Full Handoff Reports:** `docs/saksham/Klassed_Final_ML_Platform_Handoff_Report.docx` & `docs/saksham/Klassed_Final_ML_Platform_Handoff_Report.html`.

### Honest Limitations & Ownership Handoff
- **0 real student attempts today:** All student-side psychometric models (IRT priors, BKT, DINA, AIR rank curve, Deep KT) run on honest documented priors/gates; zero-touch retraining activates automatically at ≥200 students / 20,000 attempts (IRT/BKT EM) and ≥300 students (Deep KT).
- **Content-team items:** 25 flagged PYQ cross-subject mislabels (`CHEM_091..100`), blind human review for `difficulty_v21`, OCR cleanup of rejected sample rows.

---

## 2. Exact Commands to Open PR Against Saksham's Repo (Zero Conflicts)

```powershell
Set-Location C:\Users\Dell\klassed-dev

# 1. Add Saksham's repo as 'upstream' (only once)
git remote add upstream https://github.com/btw-itz-saksham/Klassed-neet-adaptive-engine.git

# 2. Fetch latest upstream main & verify 0 merge conflicts
git fetch upstream main
git merge-tree --write-tree upstream/main HEAD

# 3. Push a clean PR branch to your fork (or upstream if you have push access)
git push origin combined/ml-dev:pr/ml-full-platform-integration

# 4. Open Pull Request on GitHub:
#    Base: btw-itz-saksham/Klassed-neet-adaptive-engine (main)
#    Head: udbhav968-creator/klassed-dev-privatei (pr/ml-full-platform-integration)
```
