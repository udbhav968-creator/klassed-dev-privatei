import numpy as np

from ..student_profile_initializer import D_SCALING, _bank_by_id

TIER_INDEX = {"basic": 0, "medium": 1, "advanced": 2}
ITEM_FEATURES = 5


def build_item_table() -> dict:
    bank = _bank_by_id("unified")
    ids = sorted(bank)
    chapters = sorted({bank[i]["chapter"] for i in ids})
    chapter_index = {c: k for k, c in enumerate(chapters)}
    a = np.array([bank[i]["a"] for i in ids], dtype=np.float32)
    b = np.array([bank[i]["b"] for i in ids], dtype=np.float32)
    c = np.array([bank[i]["c"] for i in ids], dtype=np.float32)
    tier = np.array([TIER_INDEX[bank[i]["tier"]] for i in ids], dtype=np.float32)
    chapter = np.array([chapter_index[bank[i]["chapter"]] for i in ids], dtype=np.int64)
    feats = np.stack([a, b, c, tier / 2.0, np.clip(b / 2.0, -2.0, 2.0) * a], axis=1).astype(np.float32)
    return {"ids": ids, "chapters": chapters, "a": a, "b": b, "c": c, "tier": tier, "chapter": chapter, "feats": feats}


def split_items(table: dict, holdout_share: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(table["ids"])
    mask = np.zeros(n, dtype=bool)
    mask[rng.choice(n, size=int(holdout_share * n), replace=False)] = True
    return mask


def p_true(theta: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    z = np.clip(D_SCALING * a * (theta - b), -30.0, 30.0)
    return c + (1.0 - c) / (1.0 + np.exp(-z))


def simulate(table: dict, n_students: int, length: int, seed: int, dynamic: bool, cold_mask: np.ndarray, cold_rate: float) -> dict:
    rng = np.random.default_rng(seed)
    n_chapters = len(table["chapters"])
    by_chapter_seen = [np.where((table["chapter"] == k) & ~cold_mask)[0] for k in range(n_chapters)]
    by_chapter_cold = [np.where((table["chapter"] == k) & cold_mask)[0] for k in range(n_chapters)]
    item = np.zeros((n_students, length), dtype=np.int64)
    correct = np.zeros((n_students, length), dtype=np.float32)
    prob = np.zeros((n_students, length), dtype=np.float32)
    gap = np.zeros((n_students, length), dtype=np.float32)
    theta_used = np.zeros((n_students, length), dtype=np.float32)
    theta_final = np.zeros((n_students, n_chapters), dtype=np.float32)
    counts_final = np.zeros((n_students, n_chapters), dtype=np.float32)
    session_len = 20
    for s in range(n_students):
        base = rng.normal(0.0, 0.9) + rng.normal(0.0, 0.55, size=n_chapters)
        theta0 = base.copy()
        theta = base.copy()
        rate = rng.uniform(0.02, 0.10) if dynamic else 0.0
        tau = rng.uniform(10.0, 40.0)
        counts = np.zeros(n_chapters)
        t = 0
        while t < length:
            wait = float(rng.exponential(3.0)) if t > 0 else 0.0
            if dynamic and t > 0:
                theta = theta0 + (theta - theta0) * np.exp(-wait / tau)
            weak = np.exp(-(theta - theta.mean()))
            focus = rng.choice(n_chapters, size=int(rng.integers(1, 4)), replace=False, p=weak / weak.sum())
            for j in range(min(session_len, length - t)):
                k = int(focus[j % len(focus)])
                use_cold = rng.random() < cold_rate and len(by_chapter_cold[k]) > 0
                pool = by_chapter_cold[k] if use_cold else by_chapter_seen[k]
                if len(pool) == 0:
                    pool = np.where(table["chapter"] == k)[0]
                i = int(pool[rng.integers(0, len(pool))])
                p = float(p_true(theta[k], table["a"][i], table["b"][i], table["c"][i]))
                y = float(rng.random() < p)
                item[s, t], correct[s, t], prob[s, t], theta_used[s, t] = i, y, p, theta[k]
                gap[s, t] = wait if j == 0 else 0.0
                if dynamic:
                    theta[k] += rate * (1.0 + 0.5 * (1.0 - y)) / (1.0 + 0.05 * counts[k])
                counts[k] += 1
                t += 1
        theta_final[s], counts_final[s] = theta, counts
    return {"item": item, "correct": correct, "p_true": prob, "gap": gap, "theta": theta_used, "theta_final": theta_final, "counts_final": counts_final}


def make_dataset(table: dict, n_students: int, length: int, seed: int, dynamic: bool, holdout_share: float = 0.15) -> dict:
    cold_mask = split_items(table, holdout_share, seed + 7)
    n_train = int(0.7 * n_students)
    n_val = int(0.15 * n_students)
    parts = {
        "train": simulate(table, n_train, length, seed + 1, dynamic, cold_mask, 0.0),
        "val": simulate(table, n_val, length, seed + 2, dynamic, cold_mask, 0.0),
        "test": simulate(table, n_students - n_train - n_val, length, seed + 3, dynamic, cold_mask, 0.25),
    }
    return {"parts": parts, "cold_mask": cold_mask, "dynamic": dynamic}
