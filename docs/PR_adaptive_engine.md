## Adaptive test engine and topic-wise pool (ML) - first version

**Scope:** only the adaptive test and the topic-wise test. Full-length papers (`paper_generator.py`, `/next_paper`) and the
state machine are not touched. New code is in new files.

### Added
- `backend/app/adaptive_engine.py`: IRT ability + per-topic ability, allocation by importance x need, information-based
  selection with uncertainty sampling, exposure control, hygiene (no seen/duplicate/near-duplicate questions).
- `backend/app/topic_pool.py`: topic-wise paper from one topic's pool, tier mix by level, easy to hard, fallbacks.
- `backend/app/adaptive_api.py`: router with `GET /students/{id}/adaptive_paper`, `.../adaptive_paper/explain`,
  `.../topic_paper`, `GET /topics/pool_summary`.
- `model/adaptive/item_params.json` (11,652 items) and `near_duplicate_siblings.json`, exported from the ML models.
- `backend/tests/test_adaptive_engine.py` (11 tests), docs: `ADAPTIVE_ENGINE.md`, `ML_MODELS_HANDOVER.md`, `ML_REVIEW_FINDINGS.md`.

### Changed (3 lines)
- `backend/app/main.py`: `from .adaptive_api import router as adaptive_router` and `app.include_router(adaptive_router)`.
- `backend/requirements.txt`: `numpy==2.5.3` (the engine needs it; it was missing) and `httpx==0.28.1` (tests).

### Tested
`python backend/tests/test_adaptive_engine.py` -> 11 passed, in a clean environment with the repo's pinned requirements.
Mutation checks (removing de-duplication, the seen filter or exposure control) make tests fail. The wired `main.py` serves
the new endpoints and `/next_paper` still returns 180 questions.

Simulated students (the engine's own item parameters, 80 x 3 papers x 30 questions): ability error after paper 3 is
0.135 adaptive vs 0.191 random vs 0.256 rule-based; most-shown question seen by 24% of students (adaptive) vs 91%
(rule-based approximation). Simulation only.

### Not claimed
Item parameters are priors, not fitted on students (none exist). Policy constants are chosen values. No real-student
validation yet; that needs an A/B test.

### Needs a decision
Adaptive length (default 30), topic length (default 20), and whether the topic-wise pool must be a dedicated subset.

### For CI/Docker (@Rachna)
`backend/requirements.txt` now needs `numpy`. The test command is `python backend/tests/test_adaptive_engine.py` from the repo root.
