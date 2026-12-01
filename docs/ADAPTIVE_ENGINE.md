# Adaptive test engine (ML-assisted) and topic-wise pool

Status: first working version, tested on simulated students only. Full-length papers are untouched
(`paper_generator.py`, `GET /students/{id}/next_paper` stay exactly as they are).

## The three test types
| Test | Logic | Question source | Endpoint |
|---|---|---|---|
| Full length (180) | `paper_generator.generate_paper` (unchanged) | topic importance x student level | `GET /students/{id}/next_paper` |
| **Adaptive** (new) | `adaptive_engine.py` | whole bank, chosen per student | `GET /students/{id}/adaptive_paper?length=30` |
| **Topic-wise** (new) | `topic_pool.py` | one topic's own pool | `GET /students/{id}/topic_paper?topic_id=...&length=20` |

Answers from every test type go through the existing `POST /submit_attempt`, so the state machine and pace
tracking keep working. Extra endpoints: `GET /students/{id}/adaptive_paper/explain` (why these questions) and
`GET /topics/pool_summary` (questions per topic and tier, and how many non-repeating papers a topic can give).

## How the adaptive paper is built
1. **Ability**: IRT 3PL ability (EAP, prior N(0,1)) from the student's whole attempt history, plus a per-topic ability
   with a prior centred on the global one (sd 0.5), so a topic with two answers barely moves.
2. **Allocation**: topic importance (`model/topic_importance.json`) x need (1 - expected success on that topic's items),
   with a floor so mastered topics still appear and a cap of 20% of the paper per topic.
3. **Selection**: inside a topic, items are ranked by Fisher information x a "zone of proximal development" weight
   (prefers P(correct) near 0.65), at an ability sampled from the student's uncertainty (wide estimate = spread picks,
   tight estimate = focused picks), then a random pick among the best three.
4. **Exposure control**: items already shown to many students are down-weighted.
5. **Hygiene**: never a question the student already saw (if the pool is exhausted the least recent repeats are used
   and flagged `repeat`), never two near-duplicates, no duplicates. Retried submissions count once (last answer wins).

## Topic-wise paper
Only that topic's questions. Difficulty mix follows the student's rule-based level for the topic
(basic: 60/30/10, medium: 25/50/25, advanced: 10/40/50 as basic/medium/advanced %), ordered easy to hard, never repeats
a seen question, falls back to other tiers when a tier is empty (so a chapter with zero Basic questions still works).

## Test results (`python backend/tests/test_adaptive_engine.py`, 11 tests, all pass)
Run with the repo's pinned requirements plus `numpy` and `httpx`. Mutation checks: removing the retry de-duplication,
the seen-question filter or the exposure control makes the tests fail.

Simulation (SIMULATED students whose answers follow the engine's own item parameters; 80 students x 3 papers x 30 questions):

| Strategy | ability error after paper 1 | after paper 3 | questions in the 50-80% success band | most-shown question seen by | distinct questions used |
|---|---|---|---|---|---|
| random | 0.351 | 0.191 | 14.2% | 6% of students | 5,378 |
| current-style rule-based (approximation) | 0.444 | 0.256 | 13.1% | 91% | 2,364 |
| **adaptive** | **0.269** | **0.135** | **28.2%** | **24%** | **3,473** |

This shows the code does what it is designed to do. It says nothing yet about real students.

## Honesty
- Item parameters (`model/adaptive/item_params.json`) are hand-designed priors (PYQs) and cold-start predictions
  (sample papers). Nothing is fitted on real student answers because none exist yet. Questions missing from the file use
  tier averages (flagged in code).
- Constants marked "policy" in `adaptive_engine.py` and `topic_pool.py` (ZPD target 0.65, caps, tier mixes, default lengths)
  are chosen values, not measurements.
- The "rule-based" row is my re-implementation of the level logic, not the live system.
- Topics that are not in `topic_importance.json` (for example the 77 non-canonical chapter names created by loading the raw
  sample-paper file) are ignored by the allocation and only reachable by the fallback. Load the cleaned bank (see review).

## Open questions for the lead
1. Adaptive paper length (default 30) and topic paper length (default 20).
2. "Separate question pool for topic-wise": this version builds each topic pool from the shared bank. If it must be a
   dedicated subset (for example only sample-paper questions, keeping PYQs for full-length mocks), say so and add a flag.
3. Real validation needs an A/B test once about 100 students per arm exist.
