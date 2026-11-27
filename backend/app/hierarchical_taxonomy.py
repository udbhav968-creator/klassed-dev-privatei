"""
3-Stage Hierarchical Taxonomy Classifier (Subject -> Chapter -> Subtopic)
trained and benchmarked strictly on REAL Klassed NEET datasets:
  - 2,400 PYQs (ml/data/tagged_questions/neet_questions_clean.json)
  - 16,689 verified sample rows (ml/data/tagged_questions/neet_samples_001_to_101_verified.json)

Addresses the exact root causes identified in ML_ERROR_ANALYSIS_AND_PRODUCTION_AUDIT.md:
  1. Stage 1 (Subject): Dual TF-IDF (word 1-2 + char_wb 3-5) + calibrated LinearSVC
     to classify Physics / Chemistry / Biology and flag cross-subject mislabels.
  2. Stage 2 (Subject -> Chapter): Head-to-head vs chapter-resolver-v1 on the EXACT
     same deduplicated 20% holdout (seed=20261116) AND strict GroupShuffleSplit by
     paper_source. Uses dual word+char_wb TF-IDF + class_weight='balanced' + calibrated
     SVM/LogReg to overcome the Chemistry Mole Concept class-imbalance gravity well and
     OCR formula corruption.
  3. Stage 3 (Chapter -> Subtopic): Chapter-conditioned cosine-prototype / TF-IDF
     subtopic retriever evaluated on real PYQ topic_tag labels (Top-1 and Top-3).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .paths import PROJECT_ROOT

ML_ROOT = PROJECT_ROOT / "ml"
PYQ_PATH = ML_ROOT / "data" / "tagged_questions" / "neet_questions_clean.json"
SAMPLE_PATH = ML_ROOT / "data" / "tagged_questions" / "neet_samples_001_to_101_verified.json"
REPORT_PATH = PROJECT_ROOT / "backend" / "model" / "hierarchical_taxonomy_v2_report.json"
ARTIFACT_PATH = PROJECT_ROOT / "backend" / "model" / "hierarchical_taxonomy_v2.joblib"

TARGET_PRECISION = 0.90
MIN_THRESHOLD = 0.50
MIN_SELECTED_FOR_GATE = 20
HOLDOUT_FRACTION = 0.20
BENCHMARK_SEED = 20261116


def _load_chapter_resolver_helpers():
    ml_str = str(ML_ROOT)
    if ml_str not in sys.path:
        sys.path.insert(0, ml_str)
    import model.chapter_resolver as cr

    return cr


def _dual_tfidf(max_word: int = 18000, max_char: int = 22000, min_df_word: int = 2, min_df_char: int = 3) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=min_df_word,
                    max_features=max_word,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=min_df_char,
                    max_features=max_char,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def _v1_baseline_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("clf", LogisticRegression(C=10.0, max_iter=300)),
        ]
    )


def _v2_balanced_lr_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", _dual_tfidf()),
            ("clf", LogisticRegression(C=6.0, max_iter=300, class_weight="balanced")),
        ]
    )


def _v2_calibrated_svc_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", _dual_tfidf()),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(C=0.8, class_weight="balanced", dual="auto", max_iter=1000),
                    method="sigmoid",
                    cv=2,
                ),
            ),
        ]
    )


def _find_precision_threshold(
    conf: np.ndarray,
    correct: np.ndarray,
    target_precision: float = TARGET_PRECISION,
    min_selected: int = MIN_SELECTED_FOR_GATE,
) -> tuple[float, float, float, int]:
    threshold = 1.0
    for t in np.round(np.arange(MIN_THRESHOLD, 0.99, 0.01), 2):
        sel = conf >= t
        if int(sel.sum()) >= min_selected and float(correct[sel].mean()) >= target_precision:
            threshold = float(t)
            break
    sel = conf >= threshold
    cov = float(sel.mean()) if len(conf) else 0.0
    prec = float(correct[sel].mean()) if sel.any() else 0.0
    return threshold, round(cov, 4), round(prec, 4), int(sel.sum())


def _eval_chapter_candidate(
    pipe: Pipeline,
    train_texts: list[str],
    train_labels: list[str],
    hold_texts: list[str],
    hold_labels: list[str],
) -> dict:
    # Drop ultra-rare classes (<2 train examples) only if CalibratedClassifierCV(cv=2) would error
    counts = Counter(train_labels)
    min_count = min(counts.values()) if counts else 0
    if isinstance(pipe.named_steps["clf"], CalibratedClassifierCV) and min_count < 2:
        aug_t, aug_y = list(train_texts), list(train_labels)
        for txt, lbl in zip(train_texts, train_labels):
            if counts[lbl] < 2:
                aug_t.append(txt)
                aug_y.append(lbl)
                counts[lbl] = 2
        pipe.fit(aug_t, aug_y)
    else:
        pipe.fit(train_texts, train_labels)

    proba = pipe.predict_proba(hold_texts)
    pred = pipe.classes_[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    truth = np.array(hold_labels)
    correct = pred == truth
    thr, cov, prec, n_sel = _find_precision_threshold(conf, correct)
    return {
        "holdout_top1_accuracy": round(float(correct.mean()), 4),
        "holdout_macro_f1": round(float(f1_score(truth, pred, average="macro", zero_division=0)), 4),
        "confidence_threshold": thr,
        "holdout_coverage_at_threshold": cov,
        "holdout_precision_at_threshold": prec,
        "holdout_accepted_count": n_sel,
        "holdout_total": int(len(hold_labels)),
        "fitted_model": pipe,
    }


def _load_real_corpora() -> tuple[list[dict], list[dict]]:
    pyqs = json.loads(PYQ_PATH.read_text(encoding="utf-8"))
    raw_samples = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    samples = raw_samples if isinstance(raw_samples, list) else raw_samples.get("questions", [])
    return pyqs, samples


def run_stage1_subject_audit(pyqs: list[dict], samples: list[dict], cr: Any) -> tuple[dict, Pipeline]:
    """
    Stage 1: Subject classifier (Physics / Chemistry / Biology) + 5-fold OOF scan
    over all 2,400 PYQs to detect genuine cross-subject mislabels.
    """
    resolver = cr.ChapterResolver(pyq_rows=pyqs)
    dedup: dict[str, tuple[str, str, str]] = {}
    for r in pyqs:
        subj = r.get("subject")
        if subj in ("Physics", "Chemistry", "Biology"):
            dedup.setdefault(cr.content_hash(r), (cr.item_text(r), subj, r.get("paper_source") or "pyq"))
    for r in samples:
        subj = r.get("subject")
        route, _ = resolver.label_route(subj or "", r.get("chapter") or "")
        if subj in ("Physics", "Chemistry", "Biology") and route in ("exact", "alias"):
            dedup.setdefault(cr.content_hash(r), (cr.item_text(r), subj, r.get("paper_source") or "sample"))

    keys = sorted(dedup)
    texts = [dedup[k][0] for k in keys]
    labels = np.array([dedup[k][1] for k in keys])
    groups = np.array([dedup[k][2] for k in keys])

    gss = GroupShuffleSplit(n_splits=1, test_size=HOLDOUT_FRACTION, random_state=BENCHMARK_SEED)
    tr, te = next(gss.split(texts, labels, groups))
    stage1_eval = _v2_calibrated_svc_pipeline()
    stage1_eval.fit([texts[i] for i in tr], labels[tr])
    proba = stage1_eval.predict_proba([texts[i] for i in te])
    pred = stage1_eval.classes_[proba.argmax(axis=1)]
    acc = float((pred == labels[te]).mean())
    mf1 = float(f1_score(labels[te], pred, average="macro", zero_division=0))

    # 5-fold OOF mislabel audit on all 2,400 PYQs (pre-vectorized once for speed)
    pyq_texts = [cr.item_text(r) for r in pyqs]
    pyq_labels = np.array([r["subject"] for r in pyqs])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=BENCHMARK_SEED)
    flagged_mislabels = []
    for f_tr, f_va in skf.split(pyq_texts, pyq_labels):
        fold_clf = _v2_balanced_lr_pipeline()
        fold_clf.fit([pyq_texts[i] for i in f_tr], pyq_labels[f_tr])
        f_proba = fold_clf.predict_proba([pyq_texts[i] for i in f_va])
        f_pred = fold_clf.classes_[f_proba.argmax(axis=1)]
        f_conf = f_proba.max(axis=1)
        for local_i, global_i in enumerate(f_va):
            if f_pred[local_i] != pyq_labels[global_i] and f_conf[local_i] >= 0.85:
                row = pyqs[global_i]
                flagged_mislabels.append({
                    "question_id": row["question_id"],
                    "labeled_subject": row["subject"],
                    "labeled_chapter": row.get("chapter"),
                    "predicted_subject": str(f_pred[local_i]),
                    "confidence": round(float(f_conf[local_i]), 4),
                    "question_preview": str(row.get("question_text") or "")[:140].replace("\n", " "),
                })
    flagged_mislabels.sort(key=lambda x: -x["confidence"])

    final_subject_model = _v2_calibrated_svc_pipeline().fit(texts, labels)
    print(f"[Stage 1] Subject holdout acc={acc:.4f}, macro_f1={mf1:.4f}, flagged_mislabels={len(flagged_mislabels)}", flush=True)
    return {
        "train_items": int(len(tr)),
        "holdout_items_paper_grouped": int(len(te)),
        "holdout_accuracy": round(acc, 4),
        "holdout_macro_f1": round(mf1, 4),
        "flagged_pyq_cross_subject_mislabels_count": len(flagged_mislabels),
        "top_flagged_pyq_mislabels": flagged_mislabels[:15],
    }, final_subject_model


def run_stage2_chapter_benchmark(
    pyqs: list[dict],
    samples: list[dict],
    cr: Any,
) -> tuple[dict, dict[str, Pipeline], dict[str, float]]:
    """
    Stage 2: Subject-conditioned Chapter classifier.
    Head-to-head comparison against chapter-resolver-v1 on:
      (a) Exact chapter-resolver-v1 20% deduplicated holdout (seed=20261116)
      (b) Stricter paper-grouped 20% holdout (no paper shared between train & test)
    Plus live rescue count on quarantined sample-paper rows.
    """
    resolver = cr.ChapterResolver(pyq_rows=pyqs)
    rng = np.random.default_rng(BENCHMARK_SEED)

    by_subject: dict[str, dict[str, tuple[str, str, str]]] = defaultdict(dict)
    for r in pyqs:
        by_subject[r["subject"]].setdefault(
            cr.content_hash(r), (cr.item_text(r), r["chapter"], r.get("paper_source") or "pyq")
        )
    for r in samples:
        route, label = resolver.label_route(r.get("subject", ""), r.get("chapter", ""))
        if route in ("exact", "alias") and label:
            by_subject[r["subject"]].setdefault(
                cr.content_hash(r), (cr.item_text(r), label, r.get("paper_source") or "sample")
            )

    # Identify unresolved sample rows (generic / unknown) for rescue count
    unresolved_by_subject: dict[str, list[dict]] = defaultdict(list)
    for r in samples:
        route, _ = resolver.label_route(r.get("subject", ""), r.get("chapter", ""))
        if route in ("generic", "unknown"):
            unresolved_by_subject[r.get("subject", "")].append(r)

    report_by_subject: dict[str, Any] = {}
    best_models: dict[str, Pipeline] = {}
    best_thresholds: dict[str, float] = {}

    for subject, items in sorted(by_subject.items()):
        keys = sorted(items)
        texts = [items[k][0] for k in keys]
        labels = [items[k][1] for k in keys]
        groups = np.array([items[k][2] for k in keys])

        # Split A: exact chapter-resolver-v1 split
        idx = rng.permutation(len(keys))
        n_hold = int(len(keys) * HOLDOUT_FRACTION)
        hold_a, train_a = idx[:n_hold], idx[n_hold:]

        v1_res = _eval_chapter_candidate(
            _v1_baseline_pipeline(),
            [texts[i] for i in train_a],
            [labels[i] for i in train_a],
            [texts[i] for i in hold_a],
            [labels[i] for i in hold_a],
        )
        v2_lr_res = _eval_chapter_candidate(
            _v2_balanced_lr_pipeline(),
            [texts[i] for i in train_a],
            [labels[i] for i in train_a],
            [texts[i] for i in hold_a],
            [labels[i] for i in hold_a],
        )
        v2_svc_res = _eval_chapter_candidate(
            _v2_calibrated_svc_pipeline(),
            [texts[i] for i in train_a],
            [labels[i] for i in train_a],
            [texts[i] for i in hold_a],
            [labels[i] for i in hold_a],
        )

        # Pick best v2 challenger by coverage at >=90% precision (tie-break: top1_accuracy)
        candidates = [("dual_tfidf_balanced_lr", v2_lr_res), ("dual_tfidf_calibrated_svc", v2_svc_res)]
        winner_name, winner_res = max(
            candidates,
            key=lambda kv: (kv[1]["holdout_coverage_at_threshold"], kv[1]["holdout_top1_accuracy"]),
        )

        # Split B: strict GroupShuffleSplit by paper_source (zero same-paper leakage)
        gss = GroupShuffleSplit(n_splits=1, test_size=HOLDOUT_FRACTION, random_state=BENCHMARK_SEED)
        tr_b, te_b = next(gss.split(texts, labels, groups))
        v1_grp = _eval_chapter_candidate(
            _v1_baseline_pipeline(),
            [texts[i] for i in tr_b],
            [labels[i] for i in tr_b],
            [texts[i] for i in te_b],
            [labels[i] for i in te_b],
        )
        winner_factory = _v2_calibrated_svc_pipeline if winner_name == "dual_tfidf_calibrated_svc" else _v2_balanced_lr_pipeline
        v2_grp = _eval_chapter_candidate(
            winner_factory(),
            [texts[i] for i in tr_b],
            [labels[i] for i in tr_b],
            [texts[i] for i in te_b],
            [labels[i] for i in te_b],
        )

        # Fit winner on all labeled items in subject & count safe rescues among quarantined samples
        full_winner = _eval_chapter_candidate(winner_factory(), texts, labels, [texts[i] for i in hold_a], [labels[i] for i in hold_a])["fitted_model"]
        print(
            f"[Stage 2 - {subject}] v1 cov={v1_res['holdout_coverage_at_threshold']} (top1={v1_res['holdout_top1_accuracy']}) -> "
            f"v2({winner_name}) cov={winner_res['holdout_coverage_at_threshold']} (top1={winner_res['holdout_top1_accuracy']}), "
            f"paper-grp v1={v1_grp['holdout_coverage_at_threshold']} -> v2={v2_grp['holdout_coverage_at_threshold']}",
            flush=True,
        )
        best_models[subject] = full_winner
        # Use conservative threshold: max of random-holdout and paper-grouped thresholds
        safe_thr = max(winner_res["confidence_threshold"], v2_grp["confidence_threshold"])
        best_thresholds[subject] = safe_thr

        unres_rows = unresolved_by_subject.get(subject, [])
        rescued_v2 = 0
        if unres_rows and safe_thr < 1.0:
            u_proba = full_winner.predict_proba([cr.item_text(r) for r in unres_rows])
            rescued_v2 = int((u_proba.max(axis=1) >= safe_thr).sum())

        def _strip(d: dict) -> dict:
            return {k: v for k, v in d.items() if k != "fitted_model"}

        report_by_subject[subject] = {
            "total_unique_labeled": len(keys),
            "classes": len(set(labels)),
            "exact_v1_split": {
                "v1_word_lr": _strip(v1_res),
                "v2_dual_balanced_lr": _strip(v2_lr_res),
                "v2_dual_calibrated_svc": _strip(v2_svc_res),
                "winner": winner_name,
                "coverage_gain_at_90_prec": round(
                    winner_res["holdout_coverage_at_threshold"] - v1_res["holdout_coverage_at_threshold"], 4
                ),
                "top1_gain": round(
                    winner_res["holdout_top1_accuracy"] - v1_res["holdout_top1_accuracy"], 4
                ),
            },
            "strict_paper_grouped_split": {
                "v1_word_lr": _strip(v1_grp),
                "v2_winner": _strip(v2_grp),
                "coverage_gain_at_90_prec": round(
                    v2_grp["holdout_coverage_at_threshold"] - v1_grp["holdout_coverage_at_threshold"], 4
                ),
                "top1_gain": round(
                    v2_grp["holdout_top1_accuracy"] - v1_grp["holdout_top1_accuracy"], 4
                ),
            },
            "conservative_serving_threshold": safe_thr,
            "unresolved_sample_rows_in_subject": len(unres_rows),
            "safely_rescued_by_v2_at_90_prec": rescued_v2,
        }

    return report_by_subject, best_models, best_thresholds


def run_stage3_subtopic_benchmark(
    pyqs: list[dict],
    cr: Any,
) -> tuple[dict, dict[str, dict]]:
    """
    Stage 3: Chapter-conditioned Subtopic (topic_tag) retriever/classifier
    evaluated strictly on held-out papers (GroupShuffleSplit by paper_source)
    over all 2,400 real PYQs. Uses dual word+char TF-IDF cosine prototype
    similarity (handles few-shot subtopics with 2-5 examples cleanly).
    """
    by_chapter: dict[str, list[dict]] = defaultdict(list)
    for r in pyqs:
        ch = r.get("chapter")
        tag = r.get("topic_tag")
        if ch and tag and not str(ch).startswith("General "):
            by_chapter[ch].append(r)

    total_eval = 0
    top1_hits = 0
    top3_hits = 0
    chapters_evaluated = 0
    chapter_models: dict[str, dict] = {}
    per_chapter_scores: list[dict] = []

    for ch, rows in sorted(by_chapter.items()):
        texts = [cr.item_text(r) for r in rows]
        tags = [str(r["topic_tag"]) for r in rows]
        groups = np.array([str(r.get("paper_source") or i) for i, r in enumerate(rows)])

        # Build full chapter prototype index for live serving
        full_vec = _dual_tfidf(max_word=4000, max_char=6000, min_df_word=1, min_df_char=1)
        X_full = full_vec.fit_transform(texts)
        unique_tags = sorted(set(tags))
        centroids = []
        for tg in unique_tags:
            mask = [i for i, t in enumerate(tags) if t == tg]
            c = np.asarray(X_full[mask].mean(axis=0)).ravel()
            norm = np.linalg.norm(c)
            centroids.append(c / norm if norm > 0 else c)
        chapter_models[ch] = {
            "vectorizer": full_vec,
            "tags": unique_tags,
            "centroids": np.vstack(centroids),
        }

        if len(set(groups)) < 3 or len(unique_tags) < 2 or len(rows) < 10:
            continue

        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=BENCHMARK_SEED)
        tr, te = next(gss.split(texts, tags, groups))
        tr_tags = [tags[i] for i in tr]
        seen_tr_tags = sorted(set(tr_tags))
        if len(seen_tr_tags) < 2:
            continue

        vec = _dual_tfidf(max_word=4000, max_char=6000, min_df_word=1, min_df_char=1)
        X_tr = vec.fit_transform([texts[i] for i in tr])
        X_te = vec.transform([texts[i] for i in te])
        tr_centroids = []
        for tg in seen_tr_tags:
            mask = [idx_k for idx_k, t in enumerate(tr_tags) if t == tg]
            c = np.asarray(X_tr[mask].mean(axis=0)).ravel()
            norm = np.linalg.norm(c)
            tr_centroids.append(c / norm if norm > 0 else c)
        C_mat = np.vstack(tr_centroids)
        sims = np.asarray(X_te @ C_mat.T)

        ch_n = 0
        ch_t1 = 0
        ch_t3 = 0
        for row_i, global_i in enumerate(te):
            truth = tags[global_i]
            if truth not in seen_tr_tags:
                continue
            order = np.argsort(-sims[row_i])
            top3 = [seen_tr_tags[j] for j in order[:3]]
            ch_n += 1
            if top3[0] == truth:
                ch_t1 += 1
            if truth in top3:
                ch_t3 += 1

        if ch_n > 0:
            chapters_evaluated += 1
            total_eval += ch_n
            top1_hits += ch_t1
            top3_hits += ch_t3
            per_chapter_scores.append({
                "chapter": ch,
                "n_eval": ch_n,
                "n_subtopics": len(seen_tr_tags),
                "top1_accuracy": round(ch_t1 / ch_n, 4),
                "top3_accuracy": round(ch_t3 / ch_n, 4),
            })

    summary = {
        "chapters_indexed": len(chapter_models),
        "chapters_evaluated_paper_grouped": chapters_evaluated,
        "heldout_questions_with_seen_subtopic": total_eval,
        "overall_top1_accuracy": round(top1_hits / max(1, total_eval), 4),
        "overall_top3_accuracy": round(top3_hits / max(1, total_eval), 4),
        "avg_subtopics_per_chapter": round(
            sum(len(m["tags"]) for m in chapter_models.values()) / max(1, len(chapter_models)), 2
        ),
        "best_chapters": sorted(per_chapter_scores, key=lambda r: (-r["top1_accuracy"], -r["n_eval"]))[:5],
        "hardest_chapters": sorted(per_chapter_scores, key=lambda r: (r["top1_accuracy"], -r["n_eval"]))[:5],
    }
    return summary, chapter_models


class HierarchicalTaxonomyPipeline:
    """In-memory 3-stage Subject -> Chapter -> Subtopic classifier."""

    def __init__(self) -> None:
        self.cr = _load_chapter_resolver_helpers()
        self.pyqs, self.samples = _load_real_corpora()
        self.stage1_report, self.subject_model = run_stage1_subject_audit(self.pyqs, self.samples, self.cr)
        self.stage2_report, self.chapter_models, self.chapter_thresholds = run_stage2_chapter_benchmark(
            self.pyqs, self.samples, self.cr
        )
        self.stage3_report, self.subtopic_models = run_stage3_subtopic_benchmark(self.pyqs, self.cr)
        self.report = {
            "pipeline_version": "hierarchical-taxonomy-v2-cpu",
            "data_basis": "real_klassed_pyq_2400_and_verified_samples_16689",
            "stage1_subject": self.stage1_report,
            "stage2_chapter_by_subject": self.stage2_report,
            "stage3_subtopic_within_chapter": self.stage3_report,
        }

    def save_report(self, path: Path = REPORT_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.report, indent=2), encoding="utf-8")
        return path

    def save_artifact(self, path: Path = ARTIFACT_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "subject_model": self.subject_model,
            "chapter_models": self.chapter_models,
            "chapter_thresholds": self.chapter_thresholds,
            "subtopic_models": self.subtopic_models,
            "report": self.report,
        }
        joblib.dump(bundle, path, compress=3)
        return path

    @classmethod
    def from_artifact(cls, path: Path = ARTIFACT_PATH) -> "HierarchicalTaxonomyPipeline":
        bundle = joblib.load(path)
        inst = cls.__new__(cls)
        inst.subject_model = bundle["subject_model"]
        inst.chapter_models = bundle["chapter_models"]
        inst.chapter_thresholds = bundle["chapter_thresholds"]
        inst.subtopic_models = bundle["subtopic_models"]
        inst.report = bundle["report"]
        return inst

    def classify(
        self,
        question_text: str,
        options: list[str] | None = None,
        subject_hint: str | None = None,
    ) -> dict:
        opts = list(options or [])
        text = " ".join([question_text] + [str(o) for o in opts])

        s_proba = self.subject_model.predict_proba([text])[0]
        s_order = np.argsort(-s_proba)
        s_top = [
            {"subject": str(self.subject_model.classes_[i]), "confidence": round(float(s_proba[i]), 4)}
            for i in s_order
        ]
        resolved_subject = subject_hint if subject_hint in self.chapter_models else s_top[0]["subject"]
        subject_conflict = bool(
            subject_hint
            and subject_hint in self.chapter_models
            and s_top[0]["subject"] != subject_hint
            and s_top[0]["confidence"] >= 0.85
        )

        ch_model = self.chapter_models[resolved_subject]
        ch_thr = self.chapter_thresholds.get(resolved_subject, 1.0)
        c_proba = ch_model.predict_proba([text])[0]
        c_order = np.argsort(-c_proba)[:3]
        c_top = [
            {"chapter": str(ch_model.classes_[i]), "confidence": round(float(c_proba[i]), 4)}
            for i in c_order
        ]
        accepted_chapter = c_top[0]["chapter"] if c_top[0]["confidence"] >= ch_thr else None

        target_ch = accepted_chapter or c_top[0]["chapter"]
        sub_top = []
        sub_bundle = self.subtopic_models.get(target_ch)
        if sub_bundle is not None:
            xq = sub_bundle["vectorizer"].transform([text])
            sims = np.asarray(xq @ sub_bundle["centroids"].T).ravel()
            order = np.argsort(-sims)[:3]
            sub_top = [
                {"subtopic_tag": sub_bundle["tags"][i], "similarity": round(float(sims[i]), 4)}
                for i in order
            ]

        return {
            "predicted_subject": s_top[0]["subject"],
            "subject_confidence": s_top[0]["confidence"],
            "subject_candidates": s_top,
            "subject_conflict_flag": subject_conflict,
            "used_subject": resolved_subject,
            "accepted_chapter": accepted_chapter,
            "chapter_abstention_threshold": ch_thr,
            "chapter_candidates": c_top,
            "subtopic_candidates_for_top_chapter": sub_top,
        }


_CACHED_PIPELINE: HierarchicalTaxonomyPipeline | None = None


def get_pipeline() -> HierarchicalTaxonomyPipeline:
    global _CACHED_PIPELINE
    if _CACHED_PIPELINE is None:
        if ARTIFACT_PATH.exists():
            _CACHED_PIPELINE = HierarchicalTaxonomyPipeline.from_artifact(ARTIFACT_PATH)
        else:
            _CACHED_PIPELINE = HierarchicalTaxonomyPipeline()
            _CACHED_PIPELINE.save_report()
            _CACHED_PIPELINE.save_artifact()
    return _CACHED_PIPELINE


def load_saved_benchmark_report() -> dict | None:
    if REPORT_PATH.exists():
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return None


def build_serving_artifact_fast(path: Path = ARTIFACT_PATH) -> Path:
    """Fit ONLY the final serving models using saved calibrated thresholds (~15s)."""
    cr = _load_chapter_resolver_helpers()
    pyqs, samples = _load_real_corpora()
    saved_report = load_saved_benchmark_report()
    if saved_report is None:
        pipe = HierarchicalTaxonomyPipeline()
        pipe.save_report()
        return pipe.save_artifact(path)

    resolver = cr.ChapterResolver(pyq_rows=pyqs)
    subj_dedup: dict[str, tuple[str, str]] = {}
    by_subject: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    for r in pyqs:
        s = r.get("subject")
        if s in ("Physics", "Chemistry", "Biology"):
            h = cr.content_hash(r)
            txt = cr.item_text(r)
            subj_dedup.setdefault(h, (txt, s))
            by_subject[s].setdefault(h, (txt, r["chapter"]))
    for r in samples:
        s = r.get("subject")
        route, lbl = resolver.label_route(s or "", r.get("chapter") or "")
        if s in ("Physics", "Chemistry", "Biology") and route in ("exact", "alias") and lbl:
            h = cr.content_hash(r)
            txt = cr.item_text(r)
            subj_dedup.setdefault(h, (txt, s))
            by_subject[s].setdefault(h, (txt, lbl))

    s_keys = sorted(subj_dedup)
    subject_model = _v2_calibrated_svc_pipeline().fit([subj_dedup[k][0] for k in s_keys], [subj_dedup[k][1] for k in s_keys])

    chapter_models: dict[str, Pipeline] = {}
    chapter_thresholds: dict[str, float] = {}
    for subj, items in sorted(by_subject.items()):
        keys = sorted(items)
        texts = [items[k][0] for k in keys]
        labels = [items[k][1] for k in keys]
        chapter_models[subj] = _eval_chapter_candidate(_v2_calibrated_svc_pipeline(), texts, labels, texts[:10], labels[:10])["fitted_model"]
        chapter_thresholds[subj] = float(saved_report["stage2_chapter_by_subject"][subj]["conservative_serving_threshold"])

    _, subtopic_models = run_stage3_subtopic_benchmark(pyqs, cr)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "subject_model": subject_model,
            "chapter_models": chapter_models,
            "chapter_thresholds": chapter_thresholds,
            "subtopic_models": subtopic_models,
            "report": saved_report,
        },
        path,
        compress=3,
    )
    return path


if __name__ == "__main__":
    if "--serving-only" in sys.argv:
        art = build_serving_artifact_fast()
        print(f"Built fast serving bundle -> {art} ({art.stat().st_size:,} bytes)")
        sys.exit(0)
    pipe = HierarchicalTaxonomyPipeline()
    out = pipe.save_report()
    art = pipe.save_artifact()
    print(f"Saved hierarchical taxonomy benchmark -> {out} and serving bundle -> {art} ({art.stat().st_size:,} bytes)")
    print(json.dumps({
        "stage1_subject": {
            k: v for k, v in pipe.stage1_report.items() if k != "top_flagged_pyq_mislabels"
        },
        "stage2_chapter_summary": {
            subj: {
                "v1_cov_90": d["exact_v1_split"]["v1_word_lr"]["holdout_coverage_at_threshold"],
                "v2_cov_90": d["exact_v1_split"]["v2_dual_calibrated_svc"]["holdout_coverage_at_threshold"]
                if d["exact_v1_split"]["winner"] == "dual_tfidf_calibrated_svc"
                else d["exact_v1_split"]["v2_dual_balanced_lr"]["holdout_coverage_at_threshold"],
                "v1_top1": d["exact_v1_split"]["v1_word_lr"]["holdout_top1_accuracy"],
                "v2_top1": d["exact_v1_split"]["v2_dual_calibrated_svc"]["holdout_top1_accuracy"]
                if d["exact_v1_split"]["winner"] == "dual_tfidf_calibrated_svc"
                else d["exact_v1_split"]["v2_dual_balanced_lr"]["holdout_top1_accuracy"],
                "paper_grp_v1_cov": d["strict_paper_grouped_split"]["v1_word_lr"]["holdout_coverage_at_threshold"],
                "paper_grp_v2_cov": d["strict_paper_grouped_split"]["v2_winner"]["holdout_coverage_at_threshold"],
                "winner": d["exact_v1_split"]["winner"],
                "conservative_thr": d["conservative_serving_threshold"],
                "rescued_samples": d["safely_rescued_by_v2_at_90_prec"],
            }
            for subj, d in pipe.stage2_report.items()
        },
        "stage3_subtopic": {
            k: v for k, v in pipe.stage3_report.items() if k not in ("best_chapters", "hardest_chapters")
        },
    }, indent=2))
