# Pull Request & Handoff Guide — Merging `combined/ml-dev` into `btw-itz-saksham/Klassed-neet-adaptive-engine:main`

**Author:** Udbhav Yadav (ML Engineer Intern)  
**Source Branch:** `udbhav968-creator/klassed-dev-privatei` → `combined/ml-dev`  
**Target Branch:** `btw-itz-saksham/Klassed-neet-adaptive-engine` → `main` (`0d2834b`)  
**Merge Conflict Status:** Verified **0 merge conflicts** via `git merge-tree --write-tree 0d2834b HEAD` (`exit 0`).

---

## 1. Copy-Paste GitHub PR Description

### Summary
Integrates the complete, audited Klassed ML/DL adaptive engine (`ml/` + `backend/` ML adapters + `frontend/` ML screens) cleanly on top of `main` (`0d2834b`), preserving all existing auth, onboarding, 180-minute CBT timer, idempotent `ExamSubmission`, and analytics flows with **zero breaking schema changes** and **zero merge conflicts**.

### Key Capabilities Added
1. **Adaptive Difficulty Step-Down (`advanced → medium → basic`) & Unseen-First Selection:**
   - Immediate step-down on 2 misses (`backend/app/state_machine.py`) and unseen-first Full CBT generation (`backend/app/paper_generator.py`).
   - Re-seeded `backend/klassed.db` from the balanced 2,400-PYQ bank (`2,350` Qs across `64` topics; `basic: 588`, `medium: 1137`, `advanced: 625`; `58` chapters with all 3 tiers).
   - Resolved `Thermodynamics` cross-subject collision into `Thermodynamics (Physics)` (22 Qs) and `Thermodynamics (Chemistry)` (21 Qs).
2. **Post-Attempt & Dashboard AIR Estimate + AI Study Plan + NCERT Socratic Hints:**
   - Post-exam and Dashboard `AirEstimatePanel.tsx` (`Full NEET` vs `NMC Reduced` syllabus toggle, raw `+4/-1` + equated marks, 2024–2026 cut-off scenarios, honest reliability banner, one-click `"Practice →"` on weak chapters).
   - Post-exam expandable **AI NCERT Hint & Trap Analysis** (`EN / हिंदी` toggle) on every incorrect question (`GET /students/{id}/remediation/{qid}`).
   - Dashboard **AI Study Plan & DINA 8-Skill Panel** (`StudyPlanPanel.tsx`) and post-exam **Speed, Question-Type & Behavior Breakdown** (`ExamTelemetryPanel.tsx`).
   - Replaced placeholder Settings tab with live `SettingsPage.tsx` (Profile + live ML Provenance & Calibration).
3. **Full Behavioral Telemetry, Serve-Time Propensity Logging & MLOps Monitoring:**
   - Frontend captures `time_spent_ms`, `was_visited`, `visit_count`, `answer_changes`, `marked_for_review` on every answered and skipped question into existing `ExamSubmission.responses` JSON (no migrations required).
   - Additive `serving_logs` table logs `predicted_p_correct`, `student_theta_at_serve`, `propensity_score`, deterministic 50/50 `policy_arm`, and `model_version` across `/adaptive_paper`, `/topic_paper`, and `/next_paper`.
   - New endpoints: `/students/{id}/telemetry`, `/students/{id}/ml_diagnostics`, `/students/{id}/remediation/{qid}`, `/mlops/live_calibration`, `/mlops/cache_stats`, `/mlops/taxonomy_benchmark`, `/mlops/model_provenance`.
   - Production retraining bridge: `backend/app/export_attempts_for_ml.py` exports live DB attempts + telemetry + propensities directly into `ml/data/training/student_attempts.csv`.
4. **3-Stage Real-Data Hierarchical Taxonomy v2 Benchmark & Error Analysis:**
   - `backend/app/hierarchical_taxonomy.py` lifts Chemistry ≥90%-precision chapter coverage from `0.00% → 13.49%` (and `15.07% → 27.21%` paper-grouped), Physics `44.08% → 52.31%`, Biology `9.78% → 19.93%` (`341` quarantined samples safely rescued), and achieves `73.79%` Top-1 / `98.23%` Top-3 subtopic retrieval.
   - Flagged `25` high-confidence cross-subject PYQ mislabels (e.g., `NEET2024_CHEM_100` Physics in Chemistry, `NEET2025_CHEM_091/098/099` Biology in Chemistry) in `docs/ML_ERROR_ANALYSIS_AND_PRODUCTION_AUDIT.md`.
5. **1-Click GPU / Colab Notebook:**
   - `notebooks/Klassed_GPU_Colab_Benchmarks.ipynb` for pretrained dense encoders (`bge-m3`, `e5-small`), GPU chapter resolution, and 200-student production retraining.

### Verification Evidence (All Green)
- `ml/`: **50 / 50** standalone ML + DL Challenger suites PASSED; **21 / 21** Core SHA-256 artifacts VERIFIED (`< 2.5s` SLA); **14 / 14** Extension artifacts verified.
- `backend/`: **11 / 11** adaptive IRT tests + **6 / 6** ML integration tests (incl. 503 guard) + **10 / 10** E2E Saksham↔ML tests PASSED.
- `frontend/`: `npm run build` (`tsc && vite build`) PASSED with 0 TypeScript/bundle errors.

### Honest Limitations & Ownership Handoff
- **0 real student attempts today:** All student-side models (IRT priors, BKT, DINA, AIR rank curve) run on honest documented priors; automatic retraining gates activate at ≥200 students / 20,000 attempts (IRT/BKT) and ≥300 students (Deep KT).
- **Content-team items:** 25 flagged PYQ cross-subject mislabels (`CHEM_091..100`), blind human review for `difficulty_v21`, OCR cleanup of rejected sample rows.
- **GPU/Colab items:** Pretrained dense encoders (`bge-m3`, `multilingual-e5-small`) remain `NOT_MEASURED` locally by design (lean CPU runtime) — ready to execute in `notebooks/Klassed_GPU_Colab_Benchmarks.ipynb`.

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
