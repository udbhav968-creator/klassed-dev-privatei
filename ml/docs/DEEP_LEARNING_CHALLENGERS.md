# Deep learning challengers

This is the deep-learning track of the Klassed ML work. It answers one question honestly: **does any deep model beat what we already have, on data we can trust?** Nothing here replaces a served model. Every deep model is a challenger behind a promotion gate.

## What the platform needs, and where each piece stands

The product idea: a student attempts a paper, the platform learns **chapter by chapter** where they are weak, and the next paper brings more questions from those chapters at a difficulty they can handle. Real NEET PYQs are part of the bank, so each model was tried with the PYQs in its training data. They are never used to score a model, because no human-verified tier exists for them.

| Need | Model | Status |
|---|---|---|
| Know the weak chapters from the answer history | Knowledge tracing (GRU, self-attention) | built and tested on simulated students; waits for 300 real students |
| Question difficulty, including PYQs | Difficulty v2.1 plus neural challengers | measured with and without PYQs, see below |
| Put every question in the right chapter | Chapter classifiers | measured on all 11,652 questions |
| Pick the next questions | Adaptive engine (already in the team repo) | uses per-chapter IRT ability today; the deep tracer plugs in after promotion |

## 1. Question difficulty, with and without the PYQs

Data: 9,264 human-verified sample-paper questions plus 2,388 PYQs. **Every score is on held-out human-verified papers**: GroupKFold(3) by paper_source over the human-verified rows; test folds and early-stopping papers are always human-labelled.

PYQ tiers are stored from a text-length formula (kappa about 0.07 against human tiers), so there are three ways to use them:
- *human only*: PYQs not used,
- *stored tiers*: PYQs added with those tiers,
- *pseudo-labelled*: PYQs labelled by the human-trained model of the same fold, kept when it is at least 0.75 confident (on average 69% of PYQs pass, and the model agrees with the stored PYQ tiers on only 41% of them).

| Model | Accuracy | Macro-F1 | Log-loss | Gate vs v2.1 |
|---|---|---|---|---|
| v2.1 TF-IDF + logistic regression, human only (the served candidate) | 0.818 | 0.761 | 0.476 | reference |
| v2.1 + PYQs with their stored tiers | 0.772 | 0.702 | 0.572 | does not pass the gate |
| v2.1 + PYQs labelled by the human-trained model | 0.817 | 0.760 | 0.490 | does not pass the gate |
| TextCNN, human only | 0.813 | 0.763 | 0.538 | does not pass the gate |
| Transformer (1 layer), human only | 0.762 | 0.705 | 0.636 | does not pass the gate |
| Sparse TF-IDF neural net, human only | 0.781 | 0.715 | 0.604 | does not pass the gate |
| TextCNN + PYQs with their stored tiers | 0.774 | 0.708 | 0.598 | does not pass the gate |
| TextCNN + PYQs labelled by the human-trained model | 0.825 | 0.773 | 0.509 | does not pass the gate |
| Ensemble v2.1 + TextCNN, human only | 0.820 | 0.767 | 0.472 | does not pass the gate |
| Ensemble v2.1 + TextCNN, with PYQ pseudo-labels | 0.821 | 0.766 | 0.469 | does not pass the gate |

Majority-class baseline: 0.522.

What using the PYQs did, against the same model trained on human labels only:

| Variant | Effect | Macro-F1 change | Log-loss change |
|---|---|---|---|
| v21_lr__plus_pyq_formula | hurts | -0.0586 | +0.0965 |
| v21_lr__plus_pyq_pseudo | neutral | -0.0007 | +0.0139 |
| textcnn__plus_pyq_formula | hurts | -0.0554 | +0.0595 |
| textcnn__plus_pyq_pseudo | helps | +0.0097 | -0.0288 |

Gate: macro-F1 gain on duplicate-free rows >= 0.01, log-loss not worse, wins on >= 3 of 3 folds.

## 2. Chapter classification on every question

Data: all 11,652 questions in the bank (sample papers and PYQs), GroupKFold(3) by paper_source; subject is an input, chapter is not. Random guessing gives top-1 0.0154. **Not comparable** to the served chapter resolver, which is scored per subject with abstention.

| Model | Top-1 | Top-3 | Macro-F1 | Gate vs the TF-IDF SVM |
|---|---|---|---|---|
| Linear SVM on TF-IDF (baseline) | 0.633 | 0.874 | 0.522 | - |
| textcnn | 0.181 | 0.387 | 0.189 | does not pass the gate |
| sparse_mlp | 0.530 | 0.741 | 0.486 | does not pass the gate |
| ensemble_svm_plus_textcnn | 0.632 | 0.861 | 0.525 | does not pass the gate |
| ensemble_svm_plus_sparse_mlp | 0.632 | 0.866 | 0.538 | does not pass the gate |
| ensemble_svm_plus_both | 0.631 | 0.863 | 0.537 | does not pass the gate |

## 3. Knowledge tracing: finding the weak chapters

**All students here are simulated** from the bank's own IRT parameters (SIMULATED students generated from the bank's own IRT parameters (3PL) with practice gains and forgetting; no real student exists). That tests the code and the idea, not real students.

Two worlds, and why:
- *Static students* (ability never changes): nothing to learn beyond ability, so a deep model **must not** beat the true model. Best deep gain over the IRT estimator here: **-0.0074 AUC**. A large positive number would mean the model sees something it should not.
- *Dynamic students* (they improve with practice and forget between sessions): best deep gain **-0.0035 AUC**.

### Predicting the next answer, dynamic students (1500 students, 100 answers each)

| Model | AUC | Log-loss | ECE | AUC on questions never seen in training |
|---|---|---|---|---|
| Oracle (the true probability; the ceiling) | 0.884 | 0.409 | 0.004 | 0.886 |
| Question difficulty only | 0.783 | 0.566 | 0.073 | 0.786 |
| IRT ability estimate (one ability per student) | 0.850 | 0.469 | 0.029 | 0.856 |
| IRT ability estimate with chapter ability (what the adaptive engine does) | 0.856 | 0.459 | 0.025 | 0.861 |
| Engineered-feature logistic regression | 0.847 | 0.473 | 0.025 | 0.854 |
| Deep: GRU tracer | 0.850 | 0.467 | 0.011 | 0.853 |
| Deep: self-attention tracer | 0.853 | 0.462 | 0.015 | 0.856 |

### Predicting the next answer, static students (the control)

| Model | AUC | Log-loss | ECE | AUC on questions never seen in training |
|---|---|---|---|---|
| Oracle (the true probability; the ceiling) | 0.854 | 0.458 | 0.006 | 0.850 |
| Question difficulty only | 0.760 | 0.615 | 0.075 | 0.751 |
| IRT ability estimate (one ability per student) | 0.826 | 0.507 | 0.023 | 0.822 |
| IRT ability estimate with chapter ability (what the adaptive engine does) | 0.833 | 0.495 | 0.012 | 0.828 |
| Engineered-feature logistic regression | 0.824 | 0.511 | 0.030 | 0.819 |
| Deep: GRU tracer | 0.823 | 0.508 | 0.013 | 0.817 |
| Deep: self-attention tracer | 0.826 | 0.505 | 0.016 | 0.821 |

### Finding each student's weakest chapters (what the next paper needs), dynamic students

| Model | Rank agreement with the true chapter ability (Spearman) | True 3 weakest chapters found |
|---|---|---|
| Oracle (true chapter ability) | 1.000 | 1.00 |
| Random ranking | 0.039 | 0.32 |
| IRT, one ability per student | -0.046 | 0.29 |
| IRT with chapter ability | 0.180 | 0.43 |
| Deep: GRU tracer | -0.053 | 0.31 |
| Deep: self-attention tracer | 0.052 | 0.35 |

### The same, static students

| Model | Rank agreement with the true chapter ability (Spearman) | True 3 weakest chapters found |
|---|---|---|
| Oracle (true chapter ability) | 1.000 | 1.00 |
| Random ranking | 0.055 | 0.34 |
| IRT, one ability per student | 0.028 | 0.33 |
| IRT with chapter ability | 0.254 | 0.45 |
| Deep: GRU tracer | 0.028 | 0.34 |
| Deep: self-attention tracer | 0.129 | 0.38 |

### Do the deep tracers just need more data?

Dynamic simulated students, 360 held-out students, more and more training students:

| Model | Training students | AUC | Log-loss | Weak-chapter rank agreement (Spearman) | True 3 weakest found |
|---|---|---|---|---|---|
| IRT with chapter ability (needs no training) | - | 0.8555 | 0.4604 | 0.190 | 0.43 |
| Deep: GRU tracer | 500 | 0.8452 | 0.4746 | -0.039 | 0.31 |
| Deep: self-attention tracer | 500 | 0.8482 | 0.4698 | -0.012 | 0.32 |
| Deep: GRU tracer | 1500 | 0.8508 | 0.4655 | -0.045 | 0.31 |
| Deep: self-attention tracer | 1500 | 0.8519 | 0.4637 | 0.035 | 0.35 |
| Deep: GRU tracer | 4000 | 0.8525 | 0.4626 | -0.037 | 0.31 |
| Deep: self-attention tracer | 4000 | 0.8557 | 0.4589 | 0.086 | 0.38 |


Checks that hold: the oracle scores 1.0 and random about 0, a prediction never depends on the answer it predicts (flipping all later answers changes nothing earlier), and the numpy serving code matches PyTorch to 1.7e-07 (chapter mastery to 1.1e-07).

## 4. What none of this proves

- No real student exists in the data (0 students, 0 attempts). The knowledge-tracing gate is `WAITING_FOR_REAL_DATA`: promotion needs 300 real students and a gain over the IRT estimator on held-out students.
- Pretrained encoders were **not measured** here (the build environment could not download model weights). See section 6.
- One seed, and 3 folds for the text experiments; differences of a point or two are inside the noise.
- The neural text models are trained from scratch on about 12,000 questions. They have no pretrained language knowledge.

## 5. How it plugs into the platform

`model/deep/numpy_runtime.py` runs the trained tracer with numpy only, so the backend does not need PyTorch:

```python
from model.deep import numpy_runtime as rt
w = rt.load_gru_kt("model/deep/kt_gru_weights.npz")
state = rt.new_state(w)
state = rt.update_state(w, state, chapter, item_features, gap, correct)
mastery = rt.chapter_mastery(w, state)
```

`mastery` is the predicted chance of answering a typical question of each of the 65 chapters. Sorted ascending, it is the list of weak chapters for the adaptive engine to weight. Nothing calls it yet: promotion needs real data.

## 6. The latest pretrained models, and how to measure them

The harness exists and is tested with an offline stand-in. On a machine that can reach a model hub:

```
pip install -r model/deep/requirements-deep.txt
python -m model.deep.run_dense_challengers --models intfloat/multilingual-e5-small BAAI/bge-small-en-v1.5 BAAI/bge-m3
```

Candidates worth trying: `intfloat/multilingual-e5-small`, `BAAI/bge-small-en-v1.5`, `BAAI/bge-m3`, `Alibaba-NLP/gte-modernbert-base`, `Qwen/Qwen3-Embedding-0.6B`, `google/embeddinggemma-300m`. These names are from the author's knowledge at build time: check the current MTEB leaderboard for newer ones. Query and document prompts for E5, BGE, Qwen3-Embedding and EmbeddingGemma are set in `run_dense_challengers.py`; check them against each model card. The gates decide; the run changes no served model.

## 7. Running it

```
pip install -r model/deep/requirements-deep.txt
python -m model.deep.run_deep_challengers
```

Without PyTorch the 45 original suites and the pipeline still run (suite 48 returns early; the others use numpy and scikit-learn). With the report in place, suites 46 to 50 and the `deep_challengers_check` pipeline stage verify it.
