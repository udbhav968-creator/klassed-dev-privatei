import numpy as np

from ..difficulty_model_v21_text import NEAR_DUP_COSINE, _metrics, _nearest_train_similarity
from .gate import PROMOTION_MIN_F1_GAIN, decide_text, min_fold_wins


def build_comparison(df, y: np.ndarray, splits: list, oof_v21: np.ndarray, candidates: dict, meta: dict) -> dict:
    clean = _nearest_train_similarity(df, splits) < NEAR_DUP_COSINE
    fold_f1 = lambda P: [_metrics(P[te], y[te])["macro_f1"] for _, te in splits]
    base_f1 = fold_f1(oof_v21)
    report = {
        **meta,
        "n_rows": int(len(df)),
        "majority_baseline": round(float(np.bincount(y).max() / len(y)), 4),
        "v21_tfidf_logreg": _metrics(oof_v21, y),
        "v21_tfidf_logreg_clean_rows": _metrics(oof_v21[clean], y[clean]),
        "v21_fold_macro_f1": [round(float(v), 4) for v in base_f1],
        "share_test_rows_with_near_duplicate": round(float((~clean).mean()), 4),
        "challengers": {},
    }
    for name, P in candidates.items():
        f1s = fold_f1(P)
        report["challengers"][name] = {
            "all_rows": _metrics(P, y),
            "clean_rows": _metrics(P[clean], y[clean]),
            "fold_macro_f1": [round(float(v), 4) for v in f1s],
            "fold_macro_f1_wins_vs_v21": int(sum(1 for a, b in zip(f1s, base_f1) if a > b)),
        }
    report["gate"] = {
        "rule": f"macro-F1 gain on duplicate-free rows >= {PROMOTION_MIN_F1_GAIN}, log-loss not worse, wins on >= {min_fold_wins(len(splits))} of {len(splits)} folds",
        "verdicts": decide_text(report),
    }
    return report
