# ML models handed over (honest status)

Everything lives in the ML intern repository (`udbhav968-creator/INTERN`, branch `ml/final-audit-air-estimate-v2`).
This PR brings over only what the adaptive engine needs: item parameters and a near-duplicate map
(`model/adaptive/`). Reproduce the whole ML side with `python -m model.run_full_ml_pipeline` (18 stages, about 6 minutes, no GPU).

| Model | What it does | Basis | Accuracy / evidence |
|---|---|---|---|
| Difficulty v2.1 (text) | tier from question text | fitted on 9,264 human-labelled rows, split by paper | **82.2%** (majority baseline 52.2%), macro-F1 0.769; **not promoted**, needs the human review |
| NCERT retriever | finds the right chapter | fitted | right chapter first 34.9%, in the top 3 53.4% |
| Chapter resolver | fixes chapter labels at ingestion | fitted | Physics 68.8%, Chemistry 59.1%, Biology 56.6% top-1; acts only at >= 90% precision |
| Difficulty random forest | PYQ tier | fitted on **formula-made** labels | 77.9% measures re-learning the formula (kappa 0.07 against human labels) |
| 3PL IRT items, BKT, DINA | ability, mastery, skills | **hand-designed priors** | none: no student data to fit them |
| LinUCB | question picker | design objective, simulated reward | regret 96.8% below random on the simulated reward only |
| Rank simulator | marks to AIR | hand-set curve plus sourced cut-offs | not validated against any real score |
| AIR estimator | post-attempt rank range | math on the priors | calibrated on simulated students only |
| Adaptive engine (this PR) | next adaptive paper | IRT math on the same priors | simulated results above |

Students used for any of the above: **0**. Until about 200 real students exist, every student-facing number is prior-based.
The ML repo serves this table live at `GET /mlops/model_provenance`.
