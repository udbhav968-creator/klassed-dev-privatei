import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..difficulty_model_v2 import CATEGORICAL, NUMERIC, TIERS
from ..difficulty_model_v21_text import N_FOLDS, _ordered_proba, build_v21_pipeline, featurize_with_text
from ..sample_paper_ingestion import load_accepted_sample_rows
from .compare import build_comparison

C_GRID = (0.01, 0.05, 0.25)


def lsa_standin_encoder(dim: int = 128):
    state: dict = {}

    def encode(texts):
        if "svd" not in state:
            state["vec"] = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=60000, sublinear_tf=True).fit(texts)
            state["svd"] = TruncatedSVD(dim, random_state=0).fit(state["vec"].transform(texts))
        return state["svd"].transform(state["vec"].transform(texts))

    return encode


def _l2(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def _design(emb: np.ndarray, df, fit_idx: np.ndarray):
    tab = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL), ("num", StandardScaler(), NUMERIC)]).fit(df.iloc[fit_idx])
    scaler = StandardScaler().fit(emb[fit_idx])
    return lambda idx: np.hstack([scaler.transform(emb[idx]), tab.transform(df.iloc[idx])]).astype(np.float32)


def run_dense_difficulty(encoder, encoder_name: str, semantic: bool, seed: int = 0, max_rows: int | None = None, folds: int = N_FOLDS) -> dict:
    rows, _ = load_accepted_sample_rows()
    if max_rows:
        rows = rows[:: max(1, len(rows) // max_rows)][:max_rows]
    df = featurize_with_text(rows)
    labels = df["label"].to_numpy()
    y = np.array([TIERS.index(v) for v in labels])
    emb = _l2(encoder(df["text"].tolist()))
    splits = list(GroupKFold(n_splits=folds).split(df, labels, groups=df["group"]))
    oof_v21 = np.zeros((len(df), 3))
    oof_dense = np.zeros((len(df), 3))
    groups = df["group"].to_numpy()
    for fold, (tr, te) in enumerate(splits):
        oof_v21[te] = _ordered_proba(build_v21_pipeline().fit(df.iloc[tr], labels[tr]), df.iloc[te])
        rng = np.random.default_rng(seed + fold)
        uniq = np.unique(groups[tr])
        val_groups = set(rng.choice(uniq, size=max(1, int(0.1 * len(uniq))), replace=False).tolist())
        va_mask = np.array([g in val_groups for g in groups[tr]])
        tr_in, va = tr[~va_mask], tr[va_mask]
        make = _design(emb, df, tr_in)
        best_c, best_ll = C_GRID[0], float("inf")
        for c in C_GRID:
            clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced").fit(make(tr_in), y[tr_in])
            p = clf.predict_proba(make(va))
            ll = -float(np.mean(np.log(np.clip(p[np.arange(len(va)), np.searchsorted(clf.classes_, y[va])], 1e-9, 1.0))))
            if ll < best_ll:
                best_c, best_ll = c, ll
        make_full = _design(emb, df, tr)
        clf = LogisticRegression(C=best_c, max_iter=2000, class_weight="balanced").fit(make_full(tr), y[tr])
        proba = np.zeros((len(te), 3))
        proba[:, clf.classes_] = clf.predict_proba(make_full(te))
        oof_dense[te] = proba
    candidates = {"dense_embedding_logreg": oof_dense, "ensemble_v21_plus_dense": 0.5 * oof_v21 + 0.5 * oof_dense}
    meta = {
        "task": "question difficulty tier (basic / medium / advanced)",
        "labels": "verified sample-paper tiers (papers 001-101 accepted rows)",
        "evaluation": f"GroupKFold({folds}) by paper_source, identical folds and labels to difficulty v2.1; frozen embeddings plus the v2.1 structural features, C chosen on held-out validation papers inside each training fold",
        "encoder": encoder_name,
        "encoder_is_semantic": bool(semantic),
    }
    return build_comparison(df, y, splits, oof_v21, candidates, meta)
