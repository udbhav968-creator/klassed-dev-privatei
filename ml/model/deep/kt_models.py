import time

import numpy as np
import torch
from torch import nn

from .common import binary_log_loss, get_device, seed_everything
from .kt_baselines import (
    WARMUP_STEPS,
    feature_lr_predictions,
    irt_chapter_mastery,
    irt_eap_predictions,
    item_prior_predictions,
    probe_table,
    profile_metrics,
    score,
)
from .synthetic_students import ITEM_FEATURES


class GRUKT(nn.Module):
    def __init__(self, n_chapters: int, emb: int = 32, hidden: int = 96):
        super().__init__()
        self.chap = nn.Embedding(n_chapters, emb)
        self.item = nn.Linear(ITEM_FEATURES, emb)
        self.gru = nn.GRU(2 * emb + 2, hidden, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden + 2 * emb + 1, 96), nn.ReLU(), nn.Linear(96, 1))

    def forward(self, chapter, feats, gap, correct):
        ex = torch.cat([self.chap(chapter), self.item(feats)], dim=-1)
        g = gap.unsqueeze(-1)
        h, _ = self.gru(torch.cat([ex, correct.unsqueeze(-1), g], dim=-1))
        h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        return self.out(torch.cat([h_prev, ex, g], dim=-1)).squeeze(-1)


class AttentionBlock(nn.Module):
    def __init__(self, d: int, heads: int, drop: float):
        super().__init__()
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.ln_f = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, kv, mask):
        k = self.ln_kv(kv)
        a, _ = self.attn(self.ln_q(x), k, k, attn_mask=mask, need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.ffn(self.ln_f(x)))


class SAKT(nn.Module):
    def __init__(self, n_chapters: int, d: int = 64, heads: int = 4, layers: int = 2, max_len: int = 128, drop: float = 0.1):
        super().__init__()
        self.chap = nn.Embedding(n_chapters, d)
        self.item = nn.Linear(ITEM_FEATURES, d)
        self.corr = nn.Embedding(2, d)
        self.gap = nn.Linear(1, d)
        self.start = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([AttentionBlock(d, heads, drop) for _ in range(layers)])
        self.out = nn.Linear(d, 1)

    def forward(self, chapter, feats, gap, correct):
        b, n = chapter.shape
        ex = self.chap(chapter) + self.item(feats)
        inter = ex + self.corr(correct.long())
        q = ex + self.gap(gap.unsqueeze(-1)) + self.pos[:, :n]
        kv = torch.cat([self.start.expand(b, 1, -1), inter[:, :-1]], dim=1) + self.pos[:, :n]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=chapter.device), diagonal=1)
        x = q
        for block in self.blocks:
            x = block(x, kv, mask)
        return self.out(x).squeeze(-1)


def to_tensors(table: dict, part: dict) -> dict:
    item = part["item"]
    return {
        "chapter": torch.from_numpy(table["chapter"][item]),
        "feats": torch.from_numpy(table["feats"][item]),
        "gap": torch.from_numpy(np.log1p(part["gap"]).astype(np.float32)),
        "correct": torch.from_numpy(part["correct"]),
    }


def build_model(kind: str, n_chapters: int, length: int):
    if kind == "gru":
        return GRUKT(n_chapters), 3e-3
    return SAKT(n_chapters, max_len=max(length, 128)), 2e-3


def predict_probs(model, tensors: dict, batch: int = 128) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for s in range(0, tensors["chapter"].shape[0], batch):
            sl = slice(s, s + batch)
            logit = model(
                tensors["chapter"][sl].to(device),
                tensors["feats"][sl].to(device),
                tensors["gap"][sl].to(device),
                tensors["correct"][sl].to(device),
            )
            out.append(torch.sigmoid(logit).detach().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train_kt(kind: str, table: dict, train: dict, val: dict, epochs: int, seed: int, log=None):
    seed_everything(seed)
    device = get_device()
    tr, va = to_tensors(table, train), to_tensors(table, val)
    length = tr["chapter"].shape[1]
    model, lr = build_model(kind, len(table["chapters"]), length)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    n = tr["chapter"].shape[0]
    best, best_state, stale = float("inf"), None, 0
    started = time.time()
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(n)
        for s in range(0, n, 64):
            b = torch.from_numpy(order[s : s + 64])
            opt.zero_grad()
            c_b = tr["correct"][b].to(device)
            logit = model(tr["chapter"][b].to(device), tr["feats"][b].to(device), tr["gap"][b].to(device), c_b)
            loss_fn(logit, c_b).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        p = predict_probs(model, va)
        ll = binary_log_loss(val["correct"][:, WARMUP_STEPS:], p[:, WARMUP_STEPS:])
        if log:
            log(f"  {kind} ({device.type}) epoch {epoch + 1}: val log-loss {ll:.4f} ({time.time() - started:.0f}s)")
        if ll < best - 1e-4:
            best, stale = ll, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 4:
                break
    model = model.to("cpu")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def chapter_mastery_from_model(model, table: dict, part: dict, probes: dict) -> np.ndarray:
    t = to_tensors(table, part)
    n = t["chapter"].shape[0]
    out = np.zeros((n, len(probes["index"])))
    for k in range(len(probes["index"])):
        aug = {
            "chapter": torch.cat([t["chapter"], torch.full((n, 1), int(probes["chapter"][k]), dtype=torch.long)], dim=1),
            "feats": torch.cat([t["feats"], torch.from_numpy(probes["feats"][k]).expand(n, 1, -1)], dim=1),
            "gap": torch.cat([t["gap"], torch.full((n, 1), float(np.log1p(1.0)))], dim=1),
            "correct": torch.cat([t["correct"], torch.zeros(n, 1)], dim=1),
        }
        out[:, k] = predict_probs(model, aug)[:, -1]
    return out


def run_regime(table: dict, data: dict, epochs: int, seed: int, log=print) -> dict:
    parts = data["parts"]
    test = parts["test"]
    cold = data["cold_mask"][test["item"]]
    preds = {
        "oracle_true_probability": test["p_true"].astype(np.float64),
        "item_prior_only": item_prior_predictions(table, test),
        "irt_eap_global": irt_eap_predictions(table, test, False),
        "irt_eap_with_chapter": irt_eap_predictions(table, test, True),
        "feature_logistic_regression": feature_lr_predictions(table, parts["train"], test),
    }
    models = {}
    for kind in ("gru", "sakt"):
        log(f"training {kind} ({'dynamic' if data['dynamic'] else 'static'} students)")
        model = train_kt(kind, table, parts["train"], parts["val"], epochs, seed, log)
        models[kind] = model
        preds[f"{kind}_kt"] = predict_probs(model, to_tensors(table, test))
    result = {}
    for name, p in preds.items():
        result[name] = {"all": score(p, test), "unseen_items": score(p, test, cold), "seen_items": score(p, test, ~cold)}
    probes = probe_table(table)
    theta_true, counts = test["theta_final"], test["counts_final"]
    mastery = {
        "irt_eap_global": irt_chapter_mastery(table, test, probes, False),
        "irt_eap_with_chapter": irt_chapter_mastery(table, test, probes, True),
        "gru_kt": chapter_mastery_from_model(models["gru"], table, test, probes),
        "sakt_kt": chapter_mastery_from_model(models["sakt"], table, test, probes),
        "oracle_true_ability": theta_true.astype(np.float64),
        "random_ranking": np.random.default_rng(0).random(theta_true.shape),
    }
    for name, m in mastery.items():
        result.setdefault(name, {})["chapter_profile"] = profile_metrics(m, theta_true, counts)
    return {"results": result, "models": models, "test_part": test, "predictions": preds}
