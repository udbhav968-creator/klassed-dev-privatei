from pathlib import Path

import numpy as np

from ..deterministic_artifacts import save_npz_deterministic

WEIGHT_KEYS = ("chap", "item_w", "item_b", "gru_w_ih", "gru_w_hh", "gru_b_ih", "gru_b_hh", "out1_w", "out1_b", "out2_w", "out2_b")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def export_gru_kt(model, path: str | Path, probes: dict | None = None) -> bool:
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    arrays = {
        "chap": sd["chap.weight"],
        "item_w": sd["item.weight"],
        "item_b": sd["item.bias"],
        "gru_w_ih": sd["gru.weight_ih_l0"],
        "gru_w_hh": sd["gru.weight_hh_l0"],
        "gru_b_ih": sd["gru.bias_ih_l0"],
        "gru_b_hh": sd["gru.bias_hh_l0"],
        "out1_w": sd["out.0.weight"],
        "out1_b": sd["out.0.bias"],
        "out2_w": sd["out.2.weight"],
        "out2_b": sd["out.2.bias"],
    }
    if probes is not None:
        arrays["probe_chapter"] = np.asarray(probes["chapter"], dtype=np.int64)
        arrays["probe_feats"] = np.asarray(probes["feats"], dtype=np.float32)
    return save_npz_deterministic(path, **arrays)


def load_gru_kt(path: str | Path) -> dict:
    with np.load(path) as z:
        weights = {k: z[k].astype(np.float64) for k in WEIGHT_KEYS}
        if "probe_chapter" in z.files:
            weights["probe_chapter"] = z["probe_chapter"].astype(np.int64)
            weights["probe_feats"] = z["probe_feats"].astype(np.float64)
    return weights


def gru_cell(w: dict, x: np.ndarray, h: np.ndarray) -> np.ndarray:
    hidden = w["gru_w_hh"].shape[1]
    gi = x @ w["gru_w_ih"].T + w["gru_b_ih"]
    gh = h @ w["gru_w_hh"].T + w["gru_b_hh"]
    r = sigmoid(gi[..., :hidden] + gh[..., :hidden])
    z = sigmoid(gi[..., hidden : 2 * hidden] + gh[..., hidden : 2 * hidden])
    c = np.tanh(gi[..., 2 * hidden :] + r * gh[..., 2 * hidden :])
    return (1.0 - z) * c + z * h


def exercise_vector(w: dict, chapter: np.ndarray, feats: np.ndarray) -> np.ndarray:
    return np.concatenate([w["chap"][chapter], feats @ w["item_w"].T + w["item_b"]], axis=-1)


def head(w: dict, h_prev: np.ndarray, ex: np.ndarray, gap: np.ndarray) -> np.ndarray:
    z = np.concatenate([h_prev, ex, gap[..., None]], axis=-1)
    z = np.maximum(z @ w["out1_w"].T + w["out1_b"], 0.0)
    return sigmoid((z @ w["out2_w"].T + w["out2_b"])[..., 0])


def predict_sequence(w: dict, chapter: np.ndarray, feats: np.ndarray, gap: np.ndarray, correct: np.ndarray) -> np.ndarray:
    n, length = chapter.shape
    hidden = w["gru_w_hh"].shape[1]
    ex = exercise_vector(w, chapter, feats)
    h = np.zeros((n, hidden))
    out = np.zeros((n, length))
    for t in range(length):
        out[:, t] = head(w, h, ex[:, t], gap[:, t])
        x = np.concatenate([ex[:, t], correct[:, t : t + 1], gap[:, t : t + 1]], axis=-1)
        h = gru_cell(w, x, h)
    return out


def new_state(w: dict, n: int = 1) -> np.ndarray:
    return np.zeros((n, w["gru_w_hh"].shape[1]))


def next_probability(w: dict, state: np.ndarray, chapter: np.ndarray, feats: np.ndarray, gap: np.ndarray) -> np.ndarray:
    return head(w, state, exercise_vector(w, chapter, feats), gap)


def update_state(w: dict, state: np.ndarray, chapter: np.ndarray, feats: np.ndarray, gap: np.ndarray, correct: np.ndarray) -> np.ndarray:
    ex = exercise_vector(w, chapter, feats)
    x = np.concatenate([ex, correct[..., None], gap[..., None]], axis=-1)
    return gru_cell(w, x, state)


def final_state(w: dict, chapter: np.ndarray, feats: np.ndarray, gap: np.ndarray, correct: np.ndarray) -> np.ndarray:
    n, length = chapter.shape
    ex = exercise_vector(w, chapter, feats)
    h = np.zeros((n, w["gru_w_hh"].shape[1]))
    for t in range(length):
        h = gru_cell(w, np.concatenate([ex[:, t], correct[:, t : t + 1], gap[:, t : t + 1]], axis=-1), h)
    return h


def chapter_mastery(w: dict, state: np.ndarray, gap_value: float = 0.6931471805599453) -> np.ndarray:
    n_probes = len(w["probe_chapter"])
    ex = exercise_vector(w, w["probe_chapter"], w["probe_feats"])
    out = np.zeros((state.shape[0], n_probes))
    for i in range(state.shape[0]):
        out[i] = head(w, np.repeat(state[i : i + 1], n_probes, axis=0), ex, np.full(n_probes, gap_value))
    return out
