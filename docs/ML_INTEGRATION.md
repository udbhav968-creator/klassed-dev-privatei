# How the ML work plugs into this project

## Layout
| Path | What |
|---|---|
| `ml/` | the full ML package (see `ml/README.md`): models, data snapshot, tests, trained artifacts |
| `backend/app/adaptive_engine.py`, `topic_pool.py` | adaptive test and topic-wise pool (new, no ML-package import; numpy only) |
| `backend/app/ml_api.py` | marks / rank estimate and model provenance (imports `ml/` lazily) |
| `backend/app/adaptive_api.py` | one router with all new endpoints; `main.py` gets 2 lines |
| `model/adaptive/` | item parameters and near-duplicate map used by the adaptive engine |
| `frontend/src/features/ml/` (+ `lib/mlApi.ts`, `types/ml.ts`) | rank panel and topic picker |

`paper_generator.py`, the state machine and every existing endpoint are unchanged. The frontend wiring touches `App.tsx`, `Dashboard.tsx` and `ExamScreen.tsx` (about 35 added lines in total).

## Endpoints
| Endpoint | Purpose |
|---|---|
| `GET /students/{id}/adaptive_paper?length=30` | next adaptive paper (separate logic from full length) |
| `GET /students/{id}/adaptive_paper/explain` | why those questions (ability, allocation, predicted success) |
| `GET /students/{id}/topic_paper?topic_id=...&length=20` | topic-wise paper from that topic's own pool |
| `GET /topics/pool_summary` | per topic: subject, questions by tier, and how many non-repeating papers it gives |
| `GET /students/{id}/air_estimate?scope=latest|all&paper_number=&syllabus_mode=all|nmc_reduced` | NEET-scale marks, rank range, chapter-wise "what to study first", reliability statement |
| `GET /mlops/model_provenance` | what every model is really based on, and its evidence |

`air_estimate` gives a rank only when the evidence covers Physics, Chemistry and Biology (10 questions each); a chapter test
borrows the student's earlier answers. Retried submissions count once (last answer wins). The response always carries a
`reliability` statement, a `sensitivity` block and `range_if_assumptions_wrong`, and rounds the rank to 2 significant digits.

## Frontend wiring
| Where | What changed |
|---|---|
| `Dashboard.tsx` (Overview tab) | mounts `<AirEstimatePanel studentId refreshKey />`; the Refresh button reloads it |
| `App.tsx` (Test centre) | **Adaptive test** calls `/adaptive_paper`; **Topic-wise test** opens `TopicPicker` (topics grouped by subject, searchable, disabled below 5 questions); **Full CBT test** uses the existing `/next_paper` flow. The Dashboard "Start practice" button is unchanged (full length). "Start next" repeats the same paper type. |
| `ExamScreen.tsx` | optional `source` prop (`full` / `adaptive` / `topic`); the questions come from `loadPaper(studentId, source)`; everything else (timer, palette, submission) is untouched |
| new files | `features/ml/AirEstimatePanel.tsx`, `features/ml/TopicPicker.tsx`, `lib/mlApi.ts`, `types/ml.ts` |

Checked with the project's strict `tsc`, a production `vite build`, and 8 end-to-end UI scenarios run in a simulated browser (jsdom) against a mocked backend that serves a real AIR report and a real topic-pool summary: the rank panel and its honesty statement, the three Test-centre cards and which endpoint each calls, the URL-encoded topic request, the 503 error card, the empty state. Breaking the wiring on purpose makes those scenarios fail. The project has no frontend test runner, so those scenarios are not in the repo; they have not been run in a real browser.

## Tests
| Command (repo root) | Needs | Result when this PR was prepared |
|---|---|---|
| `python backend/tests/test_adaptive_engine.py` | backend requirements + numpy + httpx | 11 passed |
| `python backend/tests/test_ml_integration.py` | same | 6 passed (also with no scikit-learn installed) |
| `cd ml` then `python -m model.tests.test_ml_standalone_suite` | `ml/requirements-ml.txt` | 45 passed |
| `cd ml` then `python -m model.run_full_ml_pipeline` | same | 18 of 18 stages passed |

All student results in these tests come from SIMULATED students; they verify behaviour and wiring, not accuracy on real students.

## For CI and Docker
- The backend image needs `numpy` (added to `backend/requirements.txt`) and the `ml/` folder copied in. Do not exclude `ml/` in `.dockerignore`.
- Training, the 45 suites and the pipeline need `ml/requirements-ml.txt` (scikit-learn, pandas, scipy, joblib) and `PYTHONPATH=ml`.
- Size: `ml/` is about 80 MB (48 MB trained artifacts, 34 MB data).

## Decisions needed from the lead
1. Source of truth for the PYQ bank: `ml/data/` carries the ML copy (2,400 questions, recalibrated tiers); `data/tagged_questions/`
   has a different file (2,471 rows, original tags). Until this is decided the ML package is independent of the backend data.
2. The lead's `paper_generator.py` has no reduced-syllabus switch; the ML endpoints accept `syllabus_mode` but the full-length generator ignores it.
3. Adaptive paper length (default 30), topic paper length (default 20), and whether the topic-wise pool should be a dedicated subset.
4. `paper_number` is a client-side counter today; `air_estimate` defaults to the paper of the most recent attempt, which is only reliable once the backend issues paper ids.
