# COMBINED BRANCH `dev/combined` (Udbhav Yadav)

This branch is for development and testing in the PRIVATE repository. It is not a pull request and nothing here has been reviewed by the team.

## What it is
`team/ml/frontend-wiring-v1` (Saksham's app as of `28973e4`, plus the ML pull requests 1 to 3) plus the INTERN deep-learning work, laid into `ml/`:
- `ml/model/deep/`: GRU and self-attention knowledge tracers, neural text models for difficulty and chapter, dense-encoder harness, promotion gates, numpy serving runtime, student simulator
- `ml/model/tests/test_deep_challengers.py`: ML suites 46 to 50
- a 19th pipeline stage, `deep_challengers_check`, and 4 new provenance entries
- `ml/docs/DEEP_LEARNING_CHALLENGERS.md`

The classical ML (IRT, BKT, DINA, difficulty v2.1, retriever, resolver, AIR estimate, forms, pipeline) was already in `ml/` from pull request 2.

## What was tested on this exact tree
- 50 of 50 ML suites inside `ml/` without PyTorch; suites 46 to 50 also with PyTorch 2.14
- backend: 11 of 11 adaptive-engine tests, 6 of 6 ML-endpoint tests
- the full 19-stage pipeline with reproducibility, run inside `ml/`
- artifact integrity and the extension registry (16 artifacts) in the `ml/` layout

## What it does not cover
- Saksham's `main` has moved since `28973e4` (new commits for the timer, session handling, question-time tracking, a fixed Adaptive button). This branch has NOT been rebased on it. Pull request 3 edits `App.tsx`, `Dashboard.tsx` and `ExamScreen.tsx`, which he also changed, so expect conflicts there.
- the frontend was not re-tested on this branch (it is unchanged from pull request 3, which passed `tsc`, `vite build` and 8 simulated-browser scenarios)
- no real student exists in the data: no deep model is promoted or served
- pretrained encoders (BGE, E5, GTE-ModernBERT, Qwen3-Embedding, EmbeddingGemma) were not measured
- the clean question-bank loader (pull request 4) is not in this branch
