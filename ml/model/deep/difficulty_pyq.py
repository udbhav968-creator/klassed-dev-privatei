import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ..difficulty_model_v2 import TIERS
from ..difficulty_model_v21_text import PYQ_PATH, _ordered_proba, build_v21_pipeline, featurize_with_text
from ..sample_paper_ingestion import load_accepted_sample_rows
from ..student_profile_initializer import _bank_by_id
from .compare import build_comparison
from .text_challenger import predict_logits, prepare_fold, softmax, train_one

DIFFICULTY_FOLDS = 3
PSEUDO_CONFIDENCE = 0.75
EPOCH_CAPS = {"textcnn": 8, "transformer": 4, "sparse_mlp": 6}
HUMAN_ONLY_ARCHS = ("textcnn", "transformer", "sparse_mlp")
PYQ_VARIANT_ARCHS = ("textcnn",)
VERDICT_BAND = 0.005


def load_pyq_rows() -> list[dict]:
    bank = _bank_by_id("unified")
    return [r for r in json.loads(PYQ_PATH.read_text(encoding="utf-8")) if r["question_id"] in bank]


def pyq_verdict(report: dict) -> dict:
    base = report["challengers"]
    out = {}
    for family, human_key in (("v21_lr", "v21_lr__human_only"), ("textcnn", "textcnn__human_only")):
        ref = report["v21_tfidf_logreg"] if family == "v21_lr" else base[human_key]["all_rows"]
        for variant in ("plus_pyq_formula", "plus_pyq_pseudo"):
            key = f"{family}__{variant}"
            if key not in base:
                continue
            delta = base[key]["all_rows"]["macro_f1"] - ref["macro_f1"]
            out[key] = {
                "macro_f1_change_vs_human_only": round(float(delta), 4),
                "log_loss_change_vs_human_only": round(float(base[key]["all_rows"]["log_loss"] - ref["log_loss"]), 4),
                "effect": "helps" if delta > VERDICT_BAND else ("hurts" if delta < -VERDICT_BAND else "neutral"),
            }
    return out


def run_difficulty_with_pyq(seed: int = 0, folds: int = DIFFICULTY_FOLDS, max_rows: int | None = None, checkpoint: str | Path | None = None) -> dict:
    human_rows, _ = load_accepted_sample_rows()
    pyq_rows = load_pyq_rows()
    if max_rows:
        human_rows = human_rows[:: max(1, len(human_rows) // max_rows)][:max_rows]
        pyq_rows = pyq_rows[:: max(1, len(pyq_rows) // (max_rows // 4))][: max_rows // 4]
    df_h = featurize_with_text(human_rows)
    df_p = featurize_with_text(pyq_rows)
    df = pd.concat([df_h, df_p], ignore_index=True)
    n_h, n = len(df_h), len(df)
    pyq_idx = np.arange(n_h, n)
    labels_h = df_h["label"].to_numpy()
    y_h = np.array([TIERS.index(v) for v in labels_h])
    y_formula = np.array([TIERS.index(v) for v in df_p["label"]])
    splits = list(GroupKFold(n_splits=folds).split(df_h, labels_h, groups=df_h["group"]))
    names = ["v21_lr__human_only", "v21_lr__plus_pyq_formula", "v21_lr__plus_pyq_pseudo"]
    names += [f"{a}__human_only" for a in HUMAN_ONLY_ARCHS]
    names += [f"{a}__{v}" for a in PYQ_VARIANT_ARCHS for v in ("plus_pyq_formula", "plus_pyq_pseudo")]
    oof = {k: np.zeros((n_h, 3)) for k in names}
    teacher_info = []
    done = 0
    if checkpoint and Path(checkpoint).exists():
        with np.load(checkpoint, allow_pickle=True) as z:
            done = int(z["done"])
            for k in names:
                oof[k] = z[k]
            teacher_info = list(z["teacher_info"])
    started = time.time()
    groups_h = df_h["group"].to_numpy()
    for fold, (tr, te) in enumerate(splits):
        if fold < done:
            continue
        lr0 = build_v21_pipeline().fit(df.iloc[tr], labels_h[tr])
        oof["v21_lr__human_only"][te] = _ordered_proba(lr0, df.iloc[te])
        teacher = _ordered_proba(lr0, df.iloc[pyq_idx])
        conf = teacher.max(axis=1) >= PSEUDO_CONFIDENCE
        y_pseudo = teacher.argmax(axis=1)
        y_formula_all = np.concatenate([y_h, y_formula])
        y_pseudo_all = np.concatenate([y_h, y_pseudo])
        idx_formula = np.concatenate([tr, pyq_idx])
        idx_pseudo = np.concatenate([tr, pyq_idx[conf]])
        tiers = np.array(TIERS)
        lr1 = build_v21_pipeline().fit(df.iloc[idx_formula], tiers[y_formula_all[idx_formula]])
        oof["v21_lr__plus_pyq_formula"][te] = _ordered_proba(lr1, df.iloc[te])
        lr2 = build_v21_pipeline().fit(df.iloc[idx_pseudo], tiers[y_pseudo_all[idx_pseudo]])
        oof["v21_lr__plus_pyq_pseudo"][te] = _ordered_proba(lr2, df.iloc[te])
        teacher_info.append(
            {
                "fold": fold,
                "teacher_confident_share": round(float(conf.mean()), 4),
                "teacher_agreement_with_stored_pyq_tiers": round(float((y_pseudo == y_formula).mean()), 4),
                "teacher_pyq_distribution": {t: round(float((y_pseudo == i).mean()), 4) for i, t in enumerate(TIERS)},
            }
        )
        rng = np.random.default_rng(seed + fold)
        uniq = np.unique(groups_h[tr])
        val_groups = set(rng.choice(uniq, size=max(1, int(0.1 * len(uniq))), replace=False).tolist())
        va_mask = np.array([g in val_groups for g in groups_h[tr]])
        tr_in, va = tr[~va_mask], tr[va_mask]
        prep0 = prepare_fold(df, tr, te)
        for arch in HUMAN_ONLY_ARCHS:
            X = prep0["sparse"] if arch == "sparse_mlp" else prep0["tok"]
            model, temp = train_one(arch, X, prep0["tab"], y_formula_all, tr_in, va, len(prep0["vocab"]) + 2, prep0["sparse"].shape[1], EPOCH_CAPS[arch], seed + fold)
            oof[f"{arch}__human_only"][te] = softmax(predict_logits(model, arch, X, prep0["tab"], te) / temp)
        prep1 = prepare_fold(df, np.concatenate([tr, pyq_idx]), te)
        for arch in PYQ_VARIANT_ARCHS:
            X = prep1["sparse"] if arch == "sparse_mlp" else prep1["tok"]
            for variant, y_all, extra in (("plus_pyq_formula", y_formula_all, pyq_idx), ("plus_pyq_pseudo", y_pseudo_all, pyq_idx[conf])):
                model, temp = train_one(arch, X, prep1["tab"], y_all, np.concatenate([tr_in, extra]), va, len(prep1["vocab"]) + 2, prep1["sparse"].shape[1], EPOCH_CAPS[arch], seed + fold)
                oof[f"{arch}__{variant}"][te] = softmax(predict_logits(model, arch, X, prep1["tab"], te) / temp)
        if checkpoint:
            np.savez(checkpoint, done=fold + 1, teacher_info=np.array(teacher_info, dtype=object), **oof)
        print(f"difficulty fold {fold + 1}/{len(splits)} done, {time.time() - started:.0f}s elapsed", flush=True)

    candidates = {k: v for k, v in oof.items() if k != "v21_lr__human_only"}
    candidates["ensemble_lr_plus_textcnn__human_only"] = 0.5 * oof["v21_lr__human_only"] + 0.5 * oof["textcnn__human_only"]
    candidates["ensemble_lr_plus_textcnn__plus_pyq_pseudo"] = 0.5 * oof["v21_lr__plus_pyq_pseudo"] + 0.5 * oof["textcnn__plus_pyq_pseudo"]
    meta = {
        "task": "question difficulty tier (basic / medium / advanced)",
        "labels": "human-verified tiers decide every score; PYQ tiers are only ever training inputs",
        "evaluation": f"GroupKFold({folds}) by paper_source over the human-verified rows; test folds and early-stopping papers are always human-labelled",
        "human_rows": int(n_h),
        "pyq_rows_available_for_training": int(len(pyq_rows)),
        "pyq_variants": {
            "human_only": "PYQs not used",
            "plus_pyq_formula": "all PYQs added with their stored tiers (a text-length formula, kappa about 0.07 against human tiers)",
            "plus_pyq_pseudo": f"PYQs labelled by the human-trained v2.1 model of the same fold, kept when its confidence is at least {PSEUDO_CONFIDENCE}",
        },
        "epochs_max_by_architecture": EPOCH_CAPS,
        "seed": seed,
    }
    report = build_comparison(df_h, y_h, splits, oof["v21_lr__human_only"], candidates, meta)
    report["pyq_teacher_per_fold"] = teacher_info
    report["pyq_use_verdict"] = pyq_verdict(report)
    report["seconds"] = round(time.time() - started, 1)
    return report
