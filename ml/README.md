# ml/ : the Klassed ML package

Everything the ML intern built, in one self-contained folder. It does not read or change anything outside `ml/`
(it carries its own data snapshot in `ml/data/`).

```
ml/
  model/            81 modules: IRT, BKT, DINA, difficulty models, NCERT retriever, chapter resolver, rank simulator,
                    AIR estimator, 180-question forms and mocks, ingestion gates, honesty/provenance registry,
                    18-stage pipeline, 45 test suites, trained artifacts (SHA-256 registered)
  data/             snapshot of the ML data (PYQ bank 2,400 questions with recalibrated tiers, sample papers 16,689 rows,
                    taxonomy, prerequisite graph, training CSVs, quarantine/review lists; no diagram images)
  requirements-ml.txt   exact pinned libraries for training and the full test run
  .gitattributes    "* -text": no line-ending conversion, because the artifact registry hashes file bytes
```

## Run it (from this folder)
```
python -m venv .venv-ml
.venv-ml\Scripts\activate                       (Linux/macOS: source .venv-ml/bin/activate)
pip install -r requirements-ml.txt
$env:PYTHONPATH = (Get-Location).Path            (Linux/macOS: export PYTHONPATH=$PWD)
python -m model.tests.test_ml_standalone_suite    45 suites
python -m model.run_full_ml_pipeline              18 stages, about 6 minutes, no GPU
python -m model.verify_artifact_integrity         SHA-256 check of the shipped artifacts
```

## What the backend uses
`backend/app/ml_api.py` imports `model.air_estimator` and `model.model_provenance` from here, lazily. That path needs
**numpy only** (scikit-learn is imported lazily and is only needed for training and ingestion). If `ml/` or numpy is
missing, the ML endpoints answer 503 and the rest of the backend is unaffected.

## Deep-learning challengers (model/deep/)
GRU and self-attention knowledge tracers, neural text models for difficulty and chapter, a dense-encoder harness, promotion gates, a numpy-only serving runtime and a student simulator. Nothing is promoted or served: no real student exists in the data. Read `docs/DEEP_LEARNING_CHALLENGERS.md` first.
```
pip install -r model/deep/requirements-deep.txt          only needed to retrain
python -m model.deep.run_deep_challengers                 retrain and rewrite the report
python -m model.deep.run_dense_challengers                measure pretrained encoders (needs model access)
```
Suites 46 to 50 and the pipeline stage `deep_challengers_check` run without PyTorch.

## Honest status
No student data exists, so item parameters, BKT and DINA are hand-designed priors. See `model/model_provenance_report.json`
or `GET /mlops/model_provenance`. The only models validated on real labelled data are difficulty v2.1 (82.2% vs a 52.2%
baseline, not promoted), the NCERT retriever and the chapter resolver.

## Differences from the ML intern's own repository
1. `sample_paper_ingestion.py` imports the chapter resolver lazily, so serving does not need scikit-learn.
2. Suites 25, 38 and 44 check INTERN platform files (its database, Dockerfile, requirements, a syllabus constant in its own
   backend). Here those checks run only if the files exist; the ML assertions in them run everywhere.
3. `requirements-ml.txt`, `.gitattributes` and this README were added; diagram images were left out.
