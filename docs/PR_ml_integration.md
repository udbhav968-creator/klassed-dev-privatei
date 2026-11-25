## ML: full ML package, adaptive + topic-wise tests, marks / rank estimate and model provenance

Everything the ML intern built, wired into this project without changing the stable parts.
**Not changed:** `paper_generator.py`, the state machine, `/next_paper`, `/submit_attempt`, the initial assessment, any existing frontend file.

### Commits (review in this order; each is independent of the next)
1. **`ml/`: the ML package.** 81 modules, trained artifacts (SHA-256 registered), data snapshot, 45 test suites, 18-stage pipeline.
   Self-contained: it does not read or change files outside `ml/`. `.gitattributes` disables line-ending conversion there
   (the artifact registry hashes bytes).
2. **Backend.** `adaptive_engine.py` and `topic_pool.py` (separate logic for the adaptive test and a separate pool for topic-wise
   tests), `ml_api.py` (marks/rank estimate, model provenance), `adaptive_api.py` (one router), `model/adaptive/` (item parameters and
   near-duplicate map), 2 test files. `main.py` +3 lines, `requirements.txt` +2 lines (`numpy`, `httpx` for tests).
3. **Frontend.** `AirEstimatePanel.tsx`, `lib/mlApi.ts`, `types/ml.ts`: new files only, not mounted yet.
4. **Docs.** `ML_INTEGRATION.md`, `ADAPTIVE_ENGINE.md`, `ML_MODELS_HANDOVER.md`, `ML_REVIEW_FINDINGS.md`.

### New endpoints
`GET /students/{id}/adaptive_paper`, `.../adaptive_paper/explain`, `.../topic_paper`, `GET /topics/pool_summary`,
`GET /students/{id}/air_estimate`, `GET /mlops/model_provenance`. Details in `docs/ML_INTEGRATION.md`.

### Tested
| Check | Result |
|---|---|
| `python backend/tests/test_adaptive_engine.py` | 11 passed (also with the repo's pinned FastAPI/SQLAlchemy/Pydantic) |
| `python backend/tests/test_ml_integration.py` | 6 passed, with no scikit-learn installed (backend path needs numpy only) |
| `cd ml; python -m model.tests.test_ml_standalone_suite` | 45 passed |
| `cd ml; python -m model.run_full_ml_pipeline` | 18 of 18 stages passed |
| artifact integrity / runtime parity | verified (21 core + 14 extension artifacts) |
| frontend `tsc --noEmit` (strict) and `vite build` | pass with the new files |

Mutation checks: removing the retry de-duplication, the seen-question filter or exposure control makes the adaptive tests fail.

### Simulated results (SIMULATED students, the engine's own item parameters)
Ability error after 3 papers of 30 questions: adaptive 0.135, random 0.191, rule-based approximation 0.256. The most-shown
question is seen by 24% of students (adaptive) versus 91% (rule-based approximation).

### Not claimed
- No real student has ever been scored: item parameters, BKT and DINA are hand-designed priors; ranks come from an approximate
  score-to-percentile curve. Every `air_estimate` response says so (`reliability`), shows how much the unvalidated difficulty
  labels move the result (`sensitivity`), and gives a wider range that includes them.
- Real validation needs about 100 students per arm for an A/B test and real NEET scores.
- The frontend panel is type-checked and bundled but has not been rendered in a browser.

### Needs a decision (details in `docs/ML_INTEGRATION.md`)
PYQ source of truth (this repo's file vs `ml/data/`), adaptive and topic paper lengths, whether the topic pool must be a dedicated
subset, and server-issued paper ids (`paper_number` is a client counter today).

### For @Rachna (CI / Docker)
Backend image: `numpy` plus the `ml/` folder (do not exclude it). ML tests and training: `ml/requirements-ml.txt`, `PYTHONPATH=ml`.
`ml/` is about 80 MB.
