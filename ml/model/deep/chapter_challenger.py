import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from ..difficulty_model_v21_text import PYQ_PATH, question_text_blob
from ..sample_paper_ingestion import load_accepted_sample_rows
from ..student_profile_initializer import _bank_by_id
from .text_challenger import build_vocab, encode_tokens, predict_logits, softmax, train_one

CHAPTER_FOLDS = 3
CHAPTER_EPOCH_CAPS = {"textcnn": 10, "sparse_mlp": 8}
GATE_MIN_TOP1_GAIN = 0.01
GATE_MIN_FOLD_WINS = 2
SUBJECTS = ("Physics", "Chemistry", "Biology")


def load_full_bank_rows() -> list[dict]:
    sample_rows, _ = load_accepted_sample_rows()
    bank = _bank_by_id("unified")
    pyq_rows = [r for r in json.loads(PYQ_PATH.read_text(encoding="utf-8")) if r["question_id"] in bank]
    out = []
    for r in sample_rows + pyq_rows:
        b = bank[r["question_id"]]
        out.append({**r, "chapter": b["chapter"], "subject": b["subject"], "text": question_text_blob(r)})
    return out


def subject_matrix(rows: list[dict]) -> np.ndarray:
    return np.array([[1.0 if r["subject"] == s else 0.0 for s in SUBJECTS] for r in rows], dtype=np.float32)


def zscore(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    return (s - s.mean(axis=1, keepdims=True)) / np.maximum(s.std(axis=1, keepdims=True), 1e-9)


def rank_metrics(scores: np.ndarray, y: np.ndarray, subjects: list[str]) -> dict:
    order = np.argsort(-scores, axis=1)
    top1 = order[:, 0] == y
    top3 = (order[:, :3] == y[:, None]).any(axis=1)
    by_subject = {s: round(float(top1[[sub == s for sub in subjects]].mean()), 4) for s in SUBJECTS}
    return {
        "top1": round(float(top1.mean()), 4),
        "top3": round(float(top3.mean()), 4),
        "macro_f1": round(float(f1_score(y, order[:, 0], average="macro")), 4),
        "top1_by_subject": by_subject,
        "n": int(len(y)),
    }


def run_chapter_challengers(seed: int = 0, max_rows: int | None = None, folds: int = CHAPTER_FOLDS, checkpoint: str | Path | None = None) -> dict:
    rows = load_full_bank_rows()
    if max_rows:
        rows = rows[::max(1, len(rows) // max_rows)][:max_rows]
    chapters = sorted({r["chapter"] for r in rows})
    n_classes = len(chapters)
    y = np.array([chapters.index(r["chapter"]) for r in rows])
    groups = np.array([str(r.get("paper_source")) for r in rows])
    subjects = [r["subject"] for r in rows]
    texts = [r["text"] for r in rows]
    tab = subject_matrix(rows)
    splits = list(GroupKFold(n_splits=folds).split(texts, y, groups=groups))
    models = ("textcnn", "sparse_mlp")
    oof = {m: np.zeros((len(rows), n_classes)) for m in models}
    oof["linear_svm_tfidf"] = np.zeros((len(rows), n_classes))
    done = 0
    if checkpoint and Path(checkpoint).exists():
        with np.load(checkpoint) as z:
            done = int(z["done"])
            for k in oof:
                oof[k] = z[k]
    started = time.time()
    for fold, (tr, te) in enumerate(splits):
        if fold < done:
            continue
        word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True).fit([texts[i] for i in tr])
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=30000, sublinear_tf=True).fit([texts[i] for i in tr])
        make = lambda idx: sparse.hstack([word.transform([texts[i] for i in idx]), char.transform([texts[i] for i in idx]), sparse.csr_matrix(tab[idx])]).tocsr().astype(np.float32)
        svm = LinearSVC(C=0.5, max_iter=2000).fit(make(tr), y[tr])
        scores = np.full((len(te), n_classes), -10.0)
        scores[:, svm.classes_] = svm.decision_function(make(te))
        oof["linear_svm_tfidf"][te] = scores
        sparse_all = make(np.arange(len(rows)))
        vocab = build_vocab([texts[i] for i in tr])
        tok = encode_tokens(texts, vocab)
        rng = np.random.default_rng(seed + fold)
        uniq = np.unique(groups[tr])
        val_groups = set(rng.choice(uniq, size=max(1, int(0.1 * len(uniq))), replace=False).tolist())
        va_mask = np.array([g in val_groups for g in groups[tr]])
        tr_in, va = tr[~va_mask], tr[va_mask]
        for arch in models:
            X = sparse_all if arch == "sparse_mlp" else tok
            model, temp = train_one(arch, X, tab, y, tr_in, va, len(vocab) + 2, sparse_all.shape[1], CHAPTER_EPOCH_CAPS[arch], seed + fold, n_classes)
            oof[arch][te] = np.log(np.clip(softmax(predict_logits(model, arch, X, tab, te) / temp), 1e-12, 1.0))
        if checkpoint:
            np.savez(checkpoint, done=fold + 1, **oof)
        print(f"chapter fold {fold + 1}/{len(splits)} done, {time.time() - started:.0f}s elapsed", flush=True)

    z = {k: zscore(v) for k, v in oof.items()}
    candidates = {k: oof[k] for k in models}
    candidates["ensemble_svm_plus_textcnn"] = z["linear_svm_tfidf"] + z["textcnn"]
    candidates["ensemble_svm_plus_sparse_mlp"] = z["linear_svm_tfidf"] + z["sparse_mlp"]
    candidates["ensemble_svm_plus_both"] = z["linear_svm_tfidf"] + z["textcnn"] + z["sparse_mlp"]
    base_folds = [rank_metrics(oof["linear_svm_tfidf"][te], y[te], [subjects[i] for i in te])["top1"] for _, te in splits]
    report = {
        "task": f"chapter classification into {n_classes} chapters",
        "data": "every question in the bank: accepted sample-paper rows plus clean PYQs",
        "n_questions": int(len(rows)),
        "evaluation": f"GroupKFold({folds}) by paper_source; subject is an input, chapter is not",
        "comparable_to_production_resolver": False,
        "label_caveat": "many sample-paper chapters were mapped at ingestion by the repository TF-IDF chapter resolver, which favours TF-IDF models in this comparison",
        "why_not_comparable": "the production resolver is trained and scored per subject with abstention thresholds; this is a plain multi-class split",
        "random_top1": round(1.0 / n_classes, 4),
        "epochs_max": CHAPTER_EPOCH_CAPS,
        "baseline_linear_svm_tfidf": rank_metrics(oof["linear_svm_tfidf"], y, subjects),
        "baseline_fold_top1": [round(float(v), 4) for v in base_folds],
        "challengers": {},
    }
    for name, S in candidates.items():
        fold_top1 = [rank_metrics(S[te], y[te], [subjects[i] for i in te])["top1"] for _, te in splits]
        wins = int(sum(1 for a, b in zip(fold_top1, base_folds) if a > b))
        entry = {"overall": rank_metrics(S, y, subjects), "fold_top1": [round(float(v), 4) for v in fold_top1], "fold_wins_vs_baseline": wins}
        entry["beats_baseline_by_the_gate"] = bool(entry["overall"]["top1"] - report["baseline_linear_svm_tfidf"]["top1"] >= GATE_MIN_TOP1_GAIN and wins >= GATE_MIN_FOLD_WINS)
        report["challengers"][name] = entry
    report["gate"] = {"rule": f"top-1 gain >= {GATE_MIN_TOP1_GAIN} over the TF-IDF linear SVM and better on >= {GATE_MIN_FOLD_WINS} of {folds} folds", "promoted": False}
    report["seconds"] = round(time.time() - started, 1)
    return report
