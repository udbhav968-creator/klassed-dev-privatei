import numpy as np
from sklearn.linear_model import LogisticRegression

from .common import binary_auc, binary_ece, binary_log_loss
from .synthetic_students import p_true

WARMUP_STEPS = 5


def irt_eap_predictions(table: dict, part: dict, chapter_level: bool, shrink_sd: float = 0.6, return_final: bool = False):
    grid = np.linspace(-4.0, 4.0, 81)
    item, y = part["item"], part["correct"]
    n, length = item.shape
    n_chapters = len(table["chapters"])
    logprior = -0.5 * grid**2
    ll_glob = np.tile(logprior, (n, 1))
    ll_chap = np.zeros((n, n_chapters, len(grid))) if chapter_level else None
    preds = np.zeros((n, length))
    rows = np.arange(n)
    for t in range(length):
        i = item[:, t]
        pg = np.clip(p_true(grid[None, :], table["a"][i][:, None], table["b"][i][:, None], table["c"][i][:, None]), 1e-6, 1 - 1e-6)
        post_g = np.exp(ll_glob - ll_glob.max(axis=1, keepdims=True))
        post_g /= post_g.sum(axis=1, keepdims=True)
        if chapter_level:
            k = table["chapter"][i]
            mean_g = (post_g * grid).sum(axis=1)
            lp = -0.5 * ((grid[None, :] - mean_g[:, None]) / shrink_sd) ** 2 + ll_chap[rows, k]
            post = np.exp(lp - lp.max(axis=1, keepdims=True))
            post /= post.sum(axis=1, keepdims=True)
        else:
            post = post_g
        preds[:, t] = (post * pg).sum(axis=1)
        yt = y[:, t][:, None]
        step = yt * np.log(pg) + (1 - yt) * np.log(1 - pg)
        ll_glob += step
        if chapter_level:
            ll_chap[rows, table["chapter"][i]] += step
    if not return_final:
        return preds
    post_g = np.exp(ll_glob - ll_glob.max(axis=1, keepdims=True))
    post_g /= post_g.sum(axis=1, keepdims=True)
    mean_g = (post_g * grid).sum(axis=1)
    if not chapter_level:
        return preds, np.repeat(mean_g[:, None], n_chapters, axis=1)
    lp = -0.5 * ((grid[None, None, :] - mean_g[:, None, None]) / shrink_sd) ** 2 + ll_chap
    post = np.exp(lp - lp.max(axis=2, keepdims=True))
    post /= post.sum(axis=2, keepdims=True)
    return preds, (post * grid).sum(axis=2)


def sequential_features(table: dict, part: dict) -> np.ndarray:
    item, y, gap = part["item"], part["correct"], part["gap"]
    n, length = item.shape
    n_chapters = len(table["chapters"])
    p0 = p_true(0.0, table["a"][item], table["b"][item], table["c"][item])
    chap = table["chapter"][item]
    ok_chap = np.zeros((n, n_chapters))
    cnt_chap = np.zeros((n, n_chapters))
    res_chap = np.zeros((n, n_chapters))
    total_ok = np.zeros(n)
    total_res = np.zeros(n)
    last3 = np.zeros((n, 3))
    rows = np.arange(n)
    feats = np.zeros((n, length, 8), dtype=np.float32)
    for t in range(length):
        k = chap[:, t]
        overall = (total_ok + 1.1) / (t + 2.0)
        cn = cnt_chap[rows, k]
        chapter_acc = (ok_chap[rows, k] + 2.0 * overall) / (cn + 2.0)
        lp = np.log(np.clip(p0[:, t], 1e-4, 1 - 1e-4) / (1 - np.clip(p0[:, t], 1e-4, 1 - 1e-4)))
        feats[:, t, 0] = lp
        feats[:, t, 1] = overall
        feats[:, t, 2] = chapter_acc
        feats[:, t, 3] = np.log1p(cn)
        feats[:, t, 4] = np.log1p(gap[:, t])
        feats[:, t, 5] = last3.mean(axis=1) if t >= 3 else overall
        feats[:, t, 6] = total_res / np.sqrt(t + 1.0)
        feats[:, t, 7] = res_chap[rows, k] / np.sqrt(cn + 1.0)
        r = y[:, t] - p0[:, t]
        ok_chap[rows, k] += y[:, t]
        cnt_chap[rows, k] += 1
        res_chap[rows, k] += r
        total_ok += y[:, t]
        total_res += r
        last3 = np.concatenate([last3[:, 1:], y[:, t : t + 1]], axis=1)
    return feats


def feature_lr_predictions(table: dict, train: dict, test: dict) -> np.ndarray:
    ftr = sequential_features(table, train)[:, WARMUP_STEPS:].reshape(-1, 8)
    ytr = train["correct"][:, WARMUP_STEPS:].reshape(-1)
    clf = LogisticRegression(C=1.0, max_iter=500).fit(ftr, ytr)
    fte = sequential_features(table, test)
    out = clf.predict_proba(fte.reshape(-1, 8))[:, 1].reshape(fte.shape[0], fte.shape[1])
    return out


def item_prior_predictions(table: dict, part: dict) -> np.ndarray:
    i = part["item"]
    return p_true(0.0, table["a"][i], table["b"][i], table["c"][i])


def score(p: np.ndarray, part: dict, selector: np.ndarray | None = None) -> dict:
    y = part["correct"][:, WARMUP_STEPS:]
    pp = p[:, WARMUP_STEPS:]
    if selector is not None:
        keep = selector[:, WARMUP_STEPS:]
        y, pp = y[keep], pp[keep]
    return {
        "auc": round(binary_auc(y.ravel(), pp.ravel()), 4),
        "log_loss": round(binary_log_loss(y.ravel(), pp.ravel()), 4),
        "ece": round(binary_ece(y.ravel(), pp.ravel()), 4),
        "n": int(np.size(y)),
    }


def probe_table(table: dict) -> dict:
    n_chapters = len(table["chapters"])
    index = np.zeros(n_chapters, dtype=np.int64)
    for k in range(n_chapters):
        members = np.where(table["chapter"] == k)[0]
        index[k] = members[np.argmin(np.abs(table["b"][members] - np.median(table["b"][members])))]
    return {"index": index, "chapter": table["chapter"][index], "feats": table["feats"][index], "a": table["a"][index], "b": table["b"][index], "c": table["c"][index]}


def irt_chapter_mastery(table: dict, part: dict, probes: dict, chapter_level: bool) -> np.ndarray:
    _, theta_hat = irt_eap_predictions(table, part, chapter_level, return_final=True)
    return p_true(theta_hat, probes["a"][None, :], probes["b"][None, :], probes["c"][None, :])


def profile_metrics(pred: np.ndarray, theta_true: np.ndarray, counts: np.ndarray, min_attempts: int = 3) -> dict:
    from scipy.stats import spearmanr

    rhos, hits = [], []
    for i in range(pred.shape[0]):
        keep = np.where(counts[i] >= min_attempts)[0]
        if len(keep) < 6:
            continue
        if np.ptp(pred[i, keep]) < 1e-12:
            rhos.append(0.0)
        else:
            rhos.append(float(spearmanr(pred[i, keep], theta_true[i, keep])[0]))
        weakest_true = set(keep[np.argsort(theta_true[i, keep])[:3]].tolist())
        weakest_pred = set(keep[np.argsort(pred[i, keep], kind="stable")[:3]].tolist())
        hits.append(len(weakest_true & weakest_pred) / 3.0)
    return {"spearman_with_true_chapter_ability": round(float(np.mean(rhos)), 4), "weakest_3_chapters_found": round(float(np.mean(hits)), 4), "students_scored": len(rhos), "min_attempts_per_chapter": min_attempts}
