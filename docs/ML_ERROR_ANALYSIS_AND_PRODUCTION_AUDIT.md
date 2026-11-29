# Klassed NEET Adaptive Engine — ML Error Analysis & Production Audit

**Author:** Udbhav Yadav (ML Engineer Intern)  
**Date:** 2026-11-27  
**Scope:** Real data-centric root-cause analysis of Chemistry chapter resolution (`0%` coverage at ≥90% precision), the 17 weak `difficulty_v21` chapters, sample-paper ingestion drops (`7,425 / 16,689`), dense-encoder readiness, and production ML fixes shipped in `combined/ml-dev`.

---

## 1. Executive Summary of Production Fixes Shipped

| Gap Audited | Production Fix Shipped | Verification |
|---|---|---|
| **`Thermodynamics` Physics/Chemistry collision** (22 Physics + 21 Chemistry PYQs sharing 1 `topic_id`) | Subject-scoped topic split in `backend/app/load_real_data.py` (`Thermodynamics (Physics)` vs `Thermodynamics (Chemistry)`), weightage-split allocation in `adaptive_engine.py`, canonical chapter mapping in NCERT RAG | Verified in `klassed.db` (64 topics) + E2E test confirming Physics failure does NOT lower Chemistry level |
| **Missing serve-time prediction & propensity logs** | Additive `serving_logs` table (`db_models.py`), deterministic 50/50 A/B arm bucketing (`assign_experiment_arm`), propensity + `predicted_p` + `theta` logged across `/adaptive_paper`, `/topic_paper`, `/next_paper`, plus `GET /mlops/live_calibration` (Brier, 10-bin ECE, IPS readiness) | E2E verified (`ServingLog` rows + live Brier/ECE + `export_attempts_for_ml.py` CSV export) |
| **Missing Speed-Accuracy & Behavioral Psychometrics** | `backend/app/behavioral_psychometrics.py` classifying `FLUENT_MASTERY`, `SLOW_MASTERY`, `CONCEPTUAL_GAP`, `SECOND_GUESS_TRAP`, `TIME_SINK_STRUGGLE`, `CARELESS_SLIP_OR_RUSH`, `RAPID_GUESS` + **Rapid-Guess-Filtered IRT Theta**; post-exam `ExamTelemetryPanel.tsx` UI | E2E verified + Frontend `tsc && vite build` clean |
| **Recomputing heavy ML endpoints on every request** | Thread-safe watermark snapshot cache (`backend/app/ml_cache.py`) keyed by `(db_bind, student_id, attempt_count, max_attempt_id, submission_count)` with instant auto-invalidation on new attempt + `GET /mlops/cache_stats` | E2E verified cache hit increment |
| **Adaptive step-down & tier imbalance** | Immediate `advanced -> medium -> basic` step-down on 2 misses (`state_machine.py`), unseen-first CBT selection (`paper_generator.py`), balanced DB bank (`basic: 588`, `medium: 1137`, `advanced: 625`) | E2E verified (`advanced -> medium -> basic -> medium`, 0 repeats) |

---

## 2. Data-Centric Error Analysis (Real Repository Evidence)

### 2.1 Why Chemistry Chapter Resolver Has `0.0%` Coverage at `≥90%` Precision
In `ml/model/sample_paper_ingestion_report.json`:
- **Physics:** `68.8%` top-1, `44.1%` coverage at `90.0%` precision (threshold `0.79`).
- **Biology:** `56.6%` top-1, `9.8%` coverage at `91.5%` precision (threshold `0.84`).
- **Chemistry:** `59.1%` top-1, **`0.0%` coverage** (threshold clamped to `1.0` because no confidence cutoff reached 90% precision).

**Root-Cause Findings from Direct PYQ Holdout Inspection (`GroupShuffleSplit` by `paper_source`, `n=583` Chemistry PYQs):**
1. **Severe Class-Imbalance Gravity Well (`Mole Concept / Stoichiometry`):**
   - `Mole Concept / Stoichiometry` accounts for **746 / 1,692 (`44.1%`)** of accepted Chemistry sample rows.
   - **All 10 top confusion pairs** in holdout collapsed into `Mole Concept / Stoichiometry`:
     - `9x` `d- and f-Block Elements` → `Mole Concept / Stoichiometry`
     - `9x` `Chemical Bonding` → `Mole Concept / Stoichiometry`
     - `8x` `Chemical Kinetics` → `Mole Concept / Stoichiometry`
     - `8x` `Redox Reactions & Electrochemistry` → `Mole Concept / Stoichiometry`
     - `7x` `Structure of Atom` → `Mole Concept / Stoichiometry`
     - `7x` `p-Block Elements` → `Mole Concept / Stoichiometry`
     - `6x` `Equilibrium` → `Mole Concept / Stoichiometry`
2. **Residual OCR Corruption Inside Source Text:**
   - Example: `"The correct order of the wavelength of ll gh t absorbed by the following complexes Is, [Co[NHa]a]3"` (`light` → `ll gh t`, `[Co(NH3)6]3+` → `[Co[NHa]a]3`, `acidity` → `acldity`). Word-level TF-IDF drops chemical formulas and broken tokens completely.
3. **Subject/Chapter Label Contamination in Source Bank:**
   - Example found in holdout errors: `"In a human trisomy condition involving chromosome 21, the total chromosome count in somatic cells is:"` is labeled `Chemistry :: Biomolecules & Polymers` instead of `Biology :: Genetics & Molecular Inheritance`.

**Actionable Fix (Next Content + ML Iteration):**
- Add `class_weight="balanced"` + character n-grams (`char_wb`, 3–5) to tolerate OCR typos and chemical formula tokens (`[Co(NH3)6]3+`, `KMnO4`, `CH3COOH`).
- Run a cross-subject anomaly pass flagging Biology-keyword items inside Chemistry (`chromosome`, `trisomy`, `somatic`, `mitosis`).
- Benchmark pretrained multilingual dense embeddings (`BAAI/bge-m3`, `intfloat/multilingual-e5-small`) on GPU/Colab.

---

### 2.2 Root Cause of the 17 Weak Chapters in `difficulty_v21` (`reliable_below_majority`)
From `ml/model/chapter_topic_evaluation_report.json` (`9,264` out-of-fold rows, `GroupKFold(5)` by paper):

| Root Cause | Chapters Affected | Concrete Examples |
|---|---|---|
| **1. Extreme Single-Tier Label Skew (87%–98% majority)** | 11 / 17 chapters | `Physics::Thermal Physics` (`54 medium / 1 basic`, maj `98.2%`), `Physics::Laws of Motion` (`179/184 medium`, maj `97.3%`), `Chemistry::Hydrocarbons` (`94.9%`), `Chemistry::Solutions` (`93.7%`), `Physics::Work, Energy & Power` (`90.6%`), `Biology::Morphology of Flowering Plants` (`89.7%`), `Physics::Ray Optics` (`89.1%`), `Chemistry::Alcohols, Phenols & Ethers` (`87.1%`) |
| **2. Small Sample Size + Non-Lexical Difficulty (Diagrams / Multi-Step Math)** | 6 / 17 chapters | `Physics::Alternating Current` (`n=31`, `58.1%` vs `67.7%` maj, `-9.7%` gap), `Physics::Rotational Motion` (`n=77`, `62.3%` vs `67.5%`, `-5.2%`), `Chemistry::Periodic Table` (`n=34`, `47.1%` vs `50.0%`), `Physics::Magnetism & Matter` (`n=41`, `56.1%` vs `58.5%`), `Physics::Semiconductor Electronics` (`n=40`, `60.0%` vs `60.0%`), `Chemistry::Equilibrium` (`n=157`, `69.4%` vs `69.4%`) |

**Key Engineering Takeaway:** For chapters where `90%–98%` of content-team labels belong to a single tier, raw accuracy vs majority is a misleading metric — track **Macro-F1** and **PR-AUC on minority tiers**, and do not promote `difficulty_v21` over `difficulty_rf` until the blind human tier review resolves label consistency across chapters.

---

### 2.3 Sample-Paper Ingestion Rejections (`7,425 / 16,689` Dropped = `44.5%`)
From `ml/model/sample_paper_ingestion_report.json`:
- **Duplicate of PYQ (`4,088`) + Duplicate Content (`1,359`) = `5,447`** (`73.4%` of rejections — legitimate deduplication protecting mock integrity).
- **Chapter Unresolved Low Confidence (`2,633`)** — primary recoverable pool once Chemistry resolver & dense encoders improve!
- **Duplicate Options (`671`) + Missing Text (`184`) + OCR Foreign/Garbled (`235`)** — requires upstream OCR cleanup (`PaddleOCR` / `Pix2Tex` / VLM batch pass) by the content/data team.
- **Label Distribution Red Flags:** `Physics::Kinematics` is `4.29x` overrepresented in samples (`53.7%` vs `12.5%` PYQ share); `Biology::Biological Classification` is `2.68x` overrepresented.

---

## 3. Pretrained Dense Encoders Readiness (Honest Status)
- **Current local serving environment (`klassed-venv`):** Lean CPU serving runtime (`numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `fastapi`, `sqlalchemy`) — `torch`, `sentence_transformers`, and `transformers` are deliberately NOT installed in production serving to keep cold-start under `< 2.5s` (`1.59s` verified).
- **Status:** `NOT_MEASURED` (honestly reported in `model_provenance.py`).
- **Exact GPU / Colab Benchmark Command (once on a machine with HuggingFace access):**
  ```bash
  pip install torch sentence-transformers
  cd ml
  python -m model.deep.run_dense_challengers
  ```
  Target candidates configured in the harness: `intfloat/multilingual-e5-small`, `BAAI/bge-small-en-v1.5`, `BAAI/bge-m3`, `Alibaba-NLP/gte-modernbert-base`, `Qwen/Qwen3-Embedding-0.6B`, `google/embeddinggemma-300m`.

---

## 4. Real-Student Retraining Activation Playbook (Zero-Touch Pipeline)
Once real students use the platform:
1. Check live readiness anytime via `GET /students/{id}/telemetry` (`retraining_readiness`) and `GET /mlops/live_calibration` (live Brier score, 10-bin ECE, per-policy-arm accuracy, IPS propensity coverage).
2. Export real DB attempts + behavioral + serve-time logs:
   ```bash
   python -m backend.app.export_attempts_for_ml --output ml/data/training/student_attempts.csv
   ```
3. Run offline retraining gates:
   - **≥200 students & ≥20,000 attempts:** `python -m model.student_response_training` (fits real 3PL IRT MML-EM + BKT EM parameters with holdout log-loss/AUC/ECE gates).
   - **≥300 students:** Deep KT (GRU / SAKT) challenger gate vs IRT-EAP on real student sequences.

---

## 5. Completed Benchmark: 3-Stage Hierarchical Taxonomy v2 (`Subject → Chapter → Subtopic`)
Implemented in `backend/app/hierarchical_taxonomy.py`, saved to `backend/model/hierarchical_taxonomy_v2_report.json`, and exposed via `GET /mlops/taxonomy_benchmark`. Trained & evaluated strictly on real Klassed PYQs (`2,400`) + verified sample papers (`16,689`), head-to-head against `chapter-resolver-v1` on the exact same deduplicated 20% holdout (`seed=20261116`) AND a stricter paper-grouped 20% holdout (`GroupShuffleSplit` by `paper_source`):

### 5.1 Stage 2 — Subject-Conditioned Chapter Resolver (`v1` vs `v2` Dual `word(1,2) + char_wb(3,5)` + Calibrated Balanced `LinearSVC`)
| Subject | `v1` Cov @ ≥90% Prec | **`v2` Cov @ ≥90% Prec** | `v1` Top-1 | **`v2` Top-1** | Paper-Grouped `v1 → v2` Cov | Quarantined Samples Safely Rescued |
|---|---:|---:|---:|---:|---:|---:|
| **Chemistry** | `0.00%` | **`13.49%`** | `59.13%` | **`62.10%`** | **`15.07% → 27.21%`** | **`+65`** |
| **Physics** | `44.08%` | **`52.31%`** | `68.77%` | **`70.69%`** | **`39.24% → 47.32%`** | **`+91`** |
| **Biology** | `9.78%` | **`19.93%`** | `56.64%` | **`60.52%`** | `7.26% → 6.90%` *(honest: paper shift still hard)* | **`+185`** |
| **Total** | — | — | — | — | — | **`341` rescued at ≥90% precision** |

### 5.2 Stage 1 — Subject Classifier & Cross-Subject PYQ Mislabel Discovery
- **Paper-grouped holdout (`n=2,393`):** Accuracy **`87.46%`**, Macro-F1 **`0.8399`**.
- **5-fold OOF audit on all `2,400` PYQs flagged `25` high-confidence (`p ≥ 0.85`) cross-subject mislabels**, exposing a systematic upstream numbering-offset bug (`CHEM_091..100` in 2024–2026 papers leaking Biology & Physics questions into Chemistry `Mole Concept / Stoichiometry`):
  - `NEET2024_CHEM_100` (`p=0.9943`): AC circuit ideal inductor (**Physics**) labeled `Chemistry :: General Principles & Metallurgy`
  - `NEET2025_CHEM_091` (`p=0.9569`): Mitochondrial ETC / Succinate dehydrogenase (**Biology**) labeled `Chemistry :: Mole Concept / Stoichiometry`
  - `RENEET2026_CHEM_096` (`p=0.9551`): *"In water, frogs respire using"* (**Biology**) labeled `Chemistry :: States of Matter`
  - `NEET2025_CHEM_099` (`p=0.9439`): Ex-situ conservation (**Biology**) labeled `Chemistry :: Mole Concept / Stoichiometry`
  - `NEET2025_CHEM_098` (`p=0.9416`): Eukaryotic 80S vs Prokaryotic 70S ribosomes (**Biology**) labeled `Chemistry :: Mole Concept / Stoichiometry`
  - `NEET2014_CHEM_079` (`p=0.9374`): Stress hormone glycogenolysis in liver (**Biology**) labeled `Chemistry :: Mole Concept / Stoichiometry`

### 5.3 Stage 3 — Chapter-Conditioned Subtopic (`topic_tag`) Retriever (Paper-Grouped Holdout)
- Indexed **`63` chapters** (avg `3.59` subtopics/chapter), evaluated **`55` chapters** (`622` held-out questions on unseen papers):
  - **Top-1 Subtopic Accuracy:** **`73.79%`**
  - **Top-3 Subtopic Accuracy:** **`98.23%`**

