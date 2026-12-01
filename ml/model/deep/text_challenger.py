import re
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from ..difficulty_model_v2 import CATEGORICAL, NUMERIC, TIERS
from ..difficulty_model_v21_text import (
    N_FOLDS,
    _ordered_proba,
    build_v21_pipeline,
    featurize_with_text,
)
from ..sample_paper_ingestion import load_accepted_sample_rows
from .common import get_device, seed_everything
from .compare import build_comparison

MAX_LEN = 160
TOKEN = re.compile(r"[a-z]+|\d+|[^\sa-z\d]")
ARCHITECTURES = ("textcnn", "transformer", "sparse_mlp")
EPOCH_CAPS = {"textcnn": 12, "transformer": 6, "sparse_mlp": 10}


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(str(text).lower())


def build_vocab(texts, min_freq: int = 2) -> dict:
    counts: dict = {}
    for t in texts:
        for w in tokenize(t):
            counts[w] = counts.get(w, 0) + 1
    return {w: i + 2 for i, w in enumerate(sorted(w for w, c in counts.items() if c >= min_freq))}


def encode_tokens(texts, vocab: dict) -> np.ndarray:
    out = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in tokenize(t)][:MAX_LEN]
        out[i, : len(ids)] = ids
    return out


def tabular_pipeline() -> ColumnTransformer:
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL), ("num", StandardScaler(), NUMERIC)]
    )


def sparse_text_pipeline() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True), "text"),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=30000, sublinear_tf=True), "text"),
        ]
    )


def to_torch_sparse(m) -> torch.Tensor:
    m = m.tocoo()
    idx = torch.from_numpy(np.vstack([m.row, m.col]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(m.data.astype(np.float32)), m.shape).coalesce()


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, tab_dim: int, emb: int = 96, filters: int = 96, widths=(2, 3, 4), hidden: int = 128, drop: float = 0.3, n_classes: int = 3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, w, padding=w // 2) for w in widths])
        self.tab = nn.Sequential(nn.Linear(tab_dim, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(filters * len(widths) + hidden, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, n_classes))

    def forward(self, tok, tab):
        e = self.emb(tok).transpose(1, 2)
        pooled = [torch.relu(c(e)).max(dim=2).values for c in self.convs]
        return self.head(torch.cat(pooled + [self.tab(tab)], dim=1))


class TextTransformer(nn.Module):
    def __init__(self, vocab_size: int, tab_dim: int, d_model: int = 64, heads: int = 4, layers: int = 1, hidden: int = 128, drop: float = 0.2, n_classes: int = 3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, MAX_LEN, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=drop, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.tab = nn.Sequential(nn.Linear(tab_dim, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d_model + hidden, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, n_classes))

    def forward(self, tok, tab):
        pad = tok == 0
        h = self.encoder(self.emb(tok) + self.pos, src_key_padding_mask=pad)
        keep = (~pad).unsqueeze(-1).float()
        pooled = (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        return self.head(torch.cat([pooled, self.tab(tab)], dim=1))


class SparseMLP(nn.Module):
    def __init__(self, n_in: int, tab_dim: int, hidden: int = 128, drop: float = 0.4, n_classes: int = 3):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_in, hidden) * 0.01)
        self.b = nn.Parameter(torch.zeros(hidden))
        self.tab = nn.Sequential(nn.Linear(tab_dim, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, n_classes))

    def forward(self, x, tab):
        h = torch.relu(torch.sparse.mm(x, self.w) + self.b)
        return self.head(torch.cat([h, self.tab(tab)], dim=1))


def class_weights(y: np.ndarray, n_classes: int = 3) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(float)
    return torch.tensor(len(y) / (n_classes * np.maximum(counts, 1.0)), dtype=torch.float32)


def make_batch(arch: str, X, tab: np.ndarray, idx: np.ndarray, device=None):
    t = torch.from_numpy(tab[idx])
    x = to_torch_sparse(X[idx]) if arch == "sparse_mlp" else torch.from_numpy(X[idx])
    if device is not None:
        return x.to(device), t.to(device)
    return x, t


def predict_logits(model, arch: str, X, tab: np.ndarray, idx: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            b = idx[s : s + batch]
            x, t = make_batch(arch, X, tab, b, device=device)
            out.append(model(x, t).detach().cpu().numpy())
    return np.concatenate(out)


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    best, best_t = float("inf"), 1.0
    for t in np.linspace(0.5, 3.0, 26):
        p = softmax(logits / t)
        nll = -float(np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1.0))))
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


def train_one(arch: str, X, tab: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, vocab_size: int, n_sparse: int, epochs: int, seed: int, n_classes: int = 3):
    seed_everything(seed)
    device = get_device()
    if arch == "textcnn":
        model, lr = TextCNN(vocab_size, tab.shape[1], n_classes=n_classes), 2e-3
    elif arch == "transformer":
        model, lr = TextTransformer(vocab_size, tab.shape[1], n_classes=n_classes), 1e-3
    else:
        model, lr = SparseMLP(n_sparse, tab.shape[1], n_classes=n_classes), 1e-3
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y[tr], n_classes).to(device), label_smoothing=0.05)
    rng = np.random.default_rng(seed)
    best, best_state, stale = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(tr)
        for s in range(0, len(order), 64):
            b = order[s : s + 64]
            x, t = make_batch(arch, X, tab, b, device=device)
            opt.zero_grad()
            loss_fn(model(x, t), torch.from_numpy(y[b]).to(device)).backward()
            opt.step()
        val = softmax(predict_logits(model, arch, X, tab, va))
        nll = -float(np.mean(np.log(np.clip(val[np.arange(len(va)), y[va]], 1e-9, 1.0))))
        if nll < best - 1e-4:
            best, stale = nll, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 3:
                break
    model = model.to("cpu")
    if best_state is not None:
        model.load_state_dict(best_state)
    logits_va = predict_logits(model, arch, X, tab, va)
    return model, fit_temperature(logits_va, y[va])


def prepare_fold(df, tr: np.ndarray, te: np.ndarray):
    vocab = build_vocab(df["text"].iloc[tr])
    tabp = tabular_pipeline().fit(df.iloc[tr])
    spp = sparse_text_pipeline().fit(df.iloc[tr])
    tab_all = tabp.transform(df).astype(np.float32)
    return {
        "vocab": vocab,
        "tab": tab_all,
        "tok": encode_tokens(df["text"].tolist(), vocab),
        "sparse": spp.transform(df).tocsr().astype(np.float32),
    }


def run_text_challengers(epochs: int = 12, seed: int = 0, max_rows: int | None = None, folds: int = N_FOLDS, architectures=ARCHITECTURES, checkpoint: str | Path | None = None) -> dict:
    rows, _ = load_accepted_sample_rows()
    if max_rows:
        rows = rows[:: max(1, len(rows) // max_rows)][:max_rows]
    df = featurize_with_text(rows)
    labels = df["label"].to_numpy()
    y = np.array([TIERS.index(v) for v in labels])
    splits = list(GroupKFold(n_splits=folds).split(df, labels, groups=df["group"]))
    oof = {a: np.zeros((len(df), 3)) for a in architectures}
    oof_v21 = np.zeros((len(df), 3))
    started = time.time()
    done = 0
    if checkpoint and Path(checkpoint).exists():
        with np.load(checkpoint) as z:
            done = int(z["done"])
            oof_v21 = z["oof_v21"]
            for a in architectures:
                oof[a] = z[f"oof_{a}"]
    for fold, (tr, te) in enumerate(splits):
        if fold < done:
            continue
        oof_v21[te] = _ordered_proba(build_v21_pipeline().fit(df.iloc[tr], labels[tr]), df.iloc[te])
        prep = prepare_fold(df, tr, te)
        groups = df["group"].to_numpy()[tr]
        rng = np.random.default_rng(seed + fold)
        uniq = np.unique(groups)
        val_groups = set(rng.choice(uniq, size=max(1, int(0.1 * len(uniq))), replace=False).tolist())
        va_mask = np.array([g in val_groups for g in groups])
        tr_in, va = tr[~va_mask], tr[va_mask]
        for arch in architectures:
            X = prep["sparse"] if arch == "sparse_mlp" else prep["tok"]
            model, temp = train_one(arch, X, prep["tab"], y, tr_in, va, len(prep["vocab"]) + 2, prep["sparse"].shape[1], min(epochs, EPOCH_CAPS[arch]), seed + fold)
            oof[arch][te] = softmax(predict_logits(model, arch, X, prep["tab"], te) / temp)
        if checkpoint:
            np.savez(checkpoint, done=fold + 1, oof_v21=oof_v21, **{f"oof_{a}": oof[a] for a in architectures})
        print(f"fold {fold + 1}/{len(splits)} done, {time.time() - started:.0f}s elapsed", flush=True)

    combos = {a: oof[a] for a in architectures}
    combos["ensemble_v21_plus_" + "_".join(architectures)] = 0.5 * oof_v21 + 0.5 * np.mean([oof[a] for a in architectures], axis=0)
    for a in architectures:
        combos[f"ensemble_v21_plus_{a}"] = 0.5 * oof_v21 + 0.5 * oof[a]
    meta = {
        "task": "question difficulty tier (basic / medium / advanced)",
        "labels": "verified sample-paper tiers (papers 001-101 accepted rows)",
        "evaluation": f"GroupKFold({folds}) by paper_source, identical folds and labels to difficulty v2.1; inner validation papers (10%) pick the epoch and a temperature",
        "epochs_max_by_architecture": {a: min(epochs, EPOCH_CAPS[a]) for a in architectures},
        "architectures": {"textcnn": "embedding 96, convolutions of width 2/3/4 with 96 filters, max-pool", "transformer": "1 layer, d=64, 4 heads, learned positions, mean-pool", "sparse_mlp": "60,000 TF-IDF features (word 1-2 + char 3-5) to 128 hidden units"},
        "seed": seed,
    }
    report = build_comparison(df, y, splits, oof_v21, combos, meta)
    report["seconds"] = round(time.time() - started, 1)
    return report
