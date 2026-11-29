# ML review of the current project (snapshot of the cloned repo on 2026-11-24)

Read: all of `backend/`, `docs/spec.md`, the model scripts, the frontend API client, types, exam screen and dashboard.
The app was not run. Data numbers come from re-implementing `load_real_data.py` on the repo's files. Re-check after pulling
the latest `main`.

| # | Finding | Evidence | Suggested action |
|---|---|---|---|
| 1 | Loading the new sample-paper file as it is adds noise: of 13,853 rows kept, 280 are OCR-corrupt, 2,928 duplicate existing PYQs, 3,860 (28%) fall into 77 topics outside the 65 canonical ones (139 topics in total) | simulated loader | load the cleaned export (9,264 accepted rows) instead; ML can provide the export script |
| 2 | The PYQ file differs from the ML copy: 2,471 vs 2,400 rows, and 1,170 shared questions have different tiers. This one still has the original tags (Physics Basic = 0) | diff by question_id | agree one source of truth for tiers |
| 3 | `generate_paper(180)` gives Physics 46, Chemistry 45, Biology 89 instead of 45/45/90; the spec says importance is normalised per subject, the code normalises globally | ran the allocator on `topic_importance.json` | allocate per subject, then per topic |
| 4 | `Thermodynamics` is one topic holding Physics and Chemistry questions; its subject is the first one loaded | counted by true subject | split into two topics (backend change) |
| 5 | No authentication: no token, every endpoint trusts `student_id`, which is derived from the name | `auth.py`, `main.py` | JWT and an access check on every student endpoint |
| 6 | `paper_number` is a client-side counter (`paperRunId + 1`, resets on reload); the initial assessment stores a global `assessment_id` | `App.tsx`, `main.py` | server-issued paper ids |
| 7 | Scores are raw percent: no +4/-1 marking, no marks out of 720, no rank | `main.py`, `Dashboard.tsx` | marks-based scoring; ML provides an AIR estimator |
| 8 | The exam sends up to 180 sequential submits with no idempotency: a retry duplicates attempts and replays the state machine | `ExamScreen.tsx` | unique key (student, question, paper) |
| 9 | The difficulty trainer uses a random split and `ideal_time_sec` as a feature, which leaks the label | `train_difficulty_model.py` | do not quote its accuracy |
| 10 | Smaller: initial-assessment state updates follow database order, not answer order; `student_attempts.csv` holds 2 fake TEST_STUDENT rows; the initial paper is random per student, so baseline scores are not comparable | code | exclude test rows before any training; use equated forms |

Dependencies on datasets owned by others (content/data teams): a single cleaned question bank, human difficulty labels
(300-question blind review), restored PYQ questions (the taxonomy counts 161 more than the bank), and real student attempts.
