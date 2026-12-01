import json
import tempfile
from pathlib import Path

import numpy as np

from model.deep.common import torch_available

MODEL_DIR = Path(__file__).resolve().parents[1]
DEEP_DIR = MODEL_DIR / "deep"


def _table():
    from model.deep.synthetic_students import build_item_table

    return build_item_table()


def ml_suite_46_synthetic_students_cold_items_and_static_vs_dynamic():
    from model.deep.synthetic_students import make_dataset

    table = _table()
    assert len(table["ids"]) == 11652 and len(table["chapters"]) == 65 and table["feats"].shape == (11652, 5)
    a = make_dataset(table, 160, 60, seed=3, dynamic=False)
    b = make_dataset(table, 160, 60, seed=3, dynamic=False)
    c = make_dataset(table, 160, 60, seed=4, dynamic=False)
    assert np.array_equal(a["parts"]["train"]["item"], b["parts"]["train"]["item"])
    assert np.array_equal(a["parts"]["test"]["correct"], b["parts"]["test"]["correct"])
    assert not np.array_equal(a["parts"]["train"]["item"], c["parts"]["train"]["item"])
    cold = a["cold_mask"]
    assert 0.14 < cold.mean() < 0.16
    for part in ("train", "val"):
        assert not cold[a["parts"][part]["item"]].any()
    assert 0.12 < cold[a["parts"]["test"]["item"]].mean() < 0.35
    train = a["parts"]["train"]
    assert train["p_true"].min() > 0.0 and train["p_true"].max() <= 1.0
    assert abs(float(train["correct"].mean()) - float(train["p_true"].mean())) < 0.03

    chapters = table["chapter"][train["item"]]
    for st in range(12):
        for k in np.unique(chapters[st]):
            assert float(np.ptp(train["theta"][st][chapters[st] == k])) < 1e-6

    dyn = make_dataset(table, 160, 60, seed=3, dynamic=True)["parts"]["train"]
    ch = table["chapter"][dyn["item"]]
    gains = []
    for st in range(dyn["item"].shape[0]):
        for k in np.unique(ch[st]):
            idx = np.where(ch[st] == k)[0]
            if len(idx) >= 5:
                gains.append(float(dyn["theta"][st][idx[-1]] - dyn["theta"][st][idx[0]]))
    assert len(gains) > 100 and float(np.mean(gains)) > 0.05


def ml_suite_47_kt_baselines_no_leakage_and_sanity():
    from model.deep.kt_baselines import (
        WARMUP_STEPS,
        feature_lr_predictions,
        irt_chapter_mastery,
        irt_eap_predictions,
        item_prior_predictions,
        probe_table,
        profile_metrics,
        score,
        sequential_features,
    )
    from model.deep.synthetic_students import make_dataset

    table = _table()
    data = make_dataset(table, 300, 60, seed=11, dynamic=False)
    pop, test = data["parts"]["train"], data["parts"]["test"]
    prior = item_prior_predictions(table, pop)
    eap_global = irt_eap_predictions(table, pop, False)
    eap_chapter = irt_eap_predictions(table, pop, True)
    for p in (prior, eap_global, eap_chapter):
        assert p.shape == pop["correct"].shape and p.min() > 0.0 and p.max() < 1.0
    s_prior, s_global, s_chapter, s_oracle = (score(p, pop)["auc"] for p in (prior, eap_global, eap_chapter, pop["p_true"].astype(float)))
    assert s_global > s_prior + 0.02 and s_chapter > s_prior + 0.02 and s_oracle >= max(s_global, s_chapter)
    lr = feature_lr_predictions(table, pop, test)
    assert lr.shape == test["correct"].shape and 0.0 < lr.min() and lr.max() < 1.0
    assert score(lr, test)["auc"] > score(item_prior_predictions(table, test), test)["auc"]

    part = {k: v[:20].copy() for k, v in test.items()}
    base_features = sequential_features(table, part)
    base_eap = irt_eap_predictions(table, part, True)
    flipped = {k: v.copy() for k, v in part.items()}
    flipped["correct"][:, 30:] = 1.0 - flipped["correct"][:, 30:]
    assert np.allclose(sequential_features(table, flipped)[:, :31], base_features[:, :31])
    new_eap = irt_eap_predictions(table, flipped, True)
    assert np.allclose(new_eap[:, :31], base_eap[:, :31]) and not np.allclose(new_eap[:, 31:], base_eap[:, 31:])

    mask = np.zeros(pop["correct"].shape, dtype=bool)
    mask[:, WARMUP_STEPS:] = True
    mask[::2] = False
    probes = probe_table(table)
    assert probes["index"].shape == (65,) and (table["chapter"][probes["index"]] == np.arange(65)).all()
    truth, counts = pop["theta_final"], pop["counts_final"]
    oracle = profile_metrics(truth, truth, counts)
    assert oracle["spearman_with_true_chapter_ability"] > 0.99 and oracle["weakest_3_chapters_found"] == 1.0
    rand = profile_metrics(np.random.default_rng(1).random(truth.shape), truth, counts)
    assert abs(rand["spearman_with_true_chapter_ability"]) < 0.1
    chapter_profile = profile_metrics(irt_chapter_mastery(table, pop, probes, True), truth, counts)
    global_profile = profile_metrics(irt_chapter_mastery(table, pop, probes, False), truth, counts)
    assert chapter_profile["spearman_with_true_chapter_ability"] > global_profile["spearman_with_true_chapter_ability"] + 0.05
    sel = score(eap_chapter, pop, mask)
    assert sel["n"] == int(mask[:, WARMUP_STEPS:].sum()) and sel["n"] < score(eap_chapter, pop)["n"]


def ml_suite_48_deep_kt_models_causality_numpy_parity_and_learning():
    if not torch_available():
        return
    import torch

    from model.deep import numpy_runtime as runtime
    from model.deep.kt_baselines import probe_table
    from model.deep.kt_models import GRUKT, SAKT, chapter_mastery_from_model, predict_probs, to_tensors, train_kt
    from model.deep.synthetic_students import make_dataset

    torch.manual_seed(0)
    n, length, k = 6, 40, 65
    chapter = torch.randint(0, k, (n, length))
    feats = torch.randn(n, length, 5)
    gap = torch.rand(n, length)
    correct = (torch.rand(n, length) > 0.5).float()
    flipped = correct.clone()
    flipped[:, 20:] = 1.0 - flipped[:, 20:]
    for model in (GRUKT(k).eval(), SAKT(k).eval()):
        with torch.no_grad():
            p = torch.sigmoid(model(chapter, feats, gap, correct)).numpy()
            q = torch.sigmoid(model(chapter, feats, gap, flipped)).numpy()
        assert float(np.abs(p[:, :21] - q[:, :21]).max()) < 1e-7
        assert float(np.abs(p[:, 21:] - q[:, 21:]).max()) > 1e-6

    gru = GRUKT(k).eval()
    with tempfile.TemporaryDirectory() as tmp:
        first, second = Path(tmp) / "a.npz", Path(tmp) / "b.npz"
        runtime.export_gru_kt(gru, first)
        runtime.export_gru_kt(gru, second)
        assert first.read_bytes() == second.read_bytes()
        w = runtime.load_gru_kt(first)
    args = [chapter.numpy()] + [x.numpy().astype(np.float64) for x in (feats, gap, correct)]
    full = runtime.predict_sequence(w, *args)
    with torch.no_grad():
        reference = torch.sigmoid(gru(chapter, feats, gap, correct)).numpy()
    assert float(np.abs(full - reference).max()) < 1e-5
    state = runtime.new_state(w, n)
    stepped = np.zeros((n, length))
    for t in range(length):
        stepped[:, t] = runtime.next_probability(w, state, args[0][:, t], args[1][:, t], args[2][:, t])
        state = runtime.update_state(w, state, args[0][:, t], args[1][:, t], args[2][:, t], args[3][:, t])
    assert float(np.abs(stepped - full).max()) < 1e-9

    table = _table()
    parts = make_dataset(table, 300, 40, seed=2, dynamic=True)["parts"]
    val = to_tensors(table, parts["val"])
    untrained = predict_probs(GRUKT(len(table["chapters"])).eval(), val)
    y = parts["val"]["correct"][:, 5:]

    def log_loss(p):
        p = np.clip(p[:, 5:], 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    trained = train_kt("gru", table, parts["train"], parts["val"], epochs=4, seed=0)
    probes = probe_table(table)
    few = {k: v[:8] for k, v in parts["test"].items()}
    mastery = chapter_mastery_from_model(trained, table, few, probes)
    assert mastery.shape == (8, 65) and mastery.min() > 0.0 and mastery.max() < 1.0
    ft = to_tensors(table, few)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "w.npz"
        runtime.export_gru_kt(trained, path, probes)
        wt = runtime.load_gru_kt(path)
    state = runtime.final_state(wt, ft["chapter"].numpy(), ft["feats"].numpy().astype(np.float64), ft["gap"].numpy().astype(np.float64), ft["correct"].numpy().astype(np.float64))
    assert float(np.abs(runtime.chapter_mastery(wt, state) - mastery).max()) < 1e-5
    assert log_loss(predict_probs(trained, val)) < log_loss(untrained) - 0.02


def ml_suite_49_deep_gate_report_registry_and_provenance():
    from model.deep import numpy_runtime as runtime
    from model.deep.gate import KT_MIN_REAL_STUDENTS, decide_kt, decide_text, min_fold_wins
    from model.ml_extension_registry import EXTENSION_ARTIFACTS, verify_extension_registry
    from model.model_provenance import build_provenance, check_consistency

    base = {"macro_f1": 0.75, "log_loss": 0.48}
    report = {
        "v21_tfidf_logreg_clean_rows": base,
        "v21_fold_macro_f1": [0.75] * 5,
        "challengers": {
            "good": {"clean_rows": {"macro_f1": 0.77, "log_loss": 0.47}, "fold_macro_f1_wins_vs_v21": 4},
            "no_gain": {"clean_rows": {"macro_f1": 0.755, "log_loss": 0.47}, "fold_macro_f1_wins_vs_v21": 5},
            "worse_log_loss": {"clean_rows": {"macro_f1": 0.78, "log_loss": 0.49}, "fold_macro_f1_wins_vs_v21": 5},
            "few_wins": {"clean_rows": {"macro_f1": 0.78, "log_loss": 0.47}, "fold_macro_f1_wins_vs_v21": 3},
        },
    }
    verdicts = decide_text(report)
    assert [verdicts[k]["beats_v21_by_the_gate"] for k in ("good", "no_gain", "worse_log_loss", "few_wins")] == [True, False, False, False]
    assert verdicts["good"]["fold_wins_needed"] == 4 and min_fold_wins(3) == 3 and min_fold_wins(5) == 4

    waiting = decide_kt(KT_MIN_REAL_STUDENTS - 1, None)
    assert waiting["status"] == "WAITING_FOR_REAL_DATA" and waiting["promoted"] is False
    strong = {"irt_eap_with_chapter": {"all": {"auc": 0.70, "log_loss": 0.60, "ece": 0.02}}, "gru_kt": {"all": {"auc": 0.72, "log_loss": 0.58, "ece": 0.02}}, "sakt_kt": {"all": {"auc": 0.70, "log_loss": 0.60, "ece": 0.02}}}
    weak = {**strong, "gru_kt": {"all": {"auc": 0.705, "log_loss": 0.61, "ece": 0.02}}}
    assert decide_kt(KT_MIN_REAL_STUDENTS, strong)["status"] == "PROMOTION_CANDIDATE_NEEDS_REVIEWER"
    assert decide_kt(KT_MIN_REAL_STUDENTS, strong)["promoted"] is False
    assert decide_kt(KT_MIN_REAL_STUDENTS, weak)["status"] == "REJECTED_ON_REAL_DATA"

    rep = json.loads((DEEP_DIR / "deep_challengers_report.json").read_text(encoding="utf-8"))
    assert rep["no_challenger_is_promoted"] is True and rep["real_students"] == 0 and rep["real_student_attempts"] == 0
    assert rep["dense_encoders"]["status"] in ("NOT_MEASURED_IN_THIS_REPORT", "MEASURED_ON_GPU")
    kt = rep["knowledge_tracing"]
    assert kt["gate"]["status"] == "WAITING_FOR_REAL_DATA" and "SIMULATED" in kt["data"]
    sanity = kt["sanity"]
    assert sanity["best_deep_auc_gain_when_there_is_nothing_to_learn"] <= 0.02
    assert sanity["best_deep_auc_gain_when_students_learn_and_forget"] > sanity["best_deep_auc_gain_when_there_is_nothing_to_learn"]
    for regime in kt["regimes"].values():
        oracle = regime["results"]["oracle_true_probability"]["all"]["auc"]
        assert all(r["all"]["auc"] <= oracle + 0.005 for r in regime["results"].values() if "all" in r)
        profile = {m: r["chapter_profile"] for m, r in regime["results"].items() if "chapter_profile" in r}
        assert profile["oracle_true_ability"]["spearman_with_true_chapter_ability"] > 0.99 and abs(profile["random_ranking"]["spearman_with_true_chapter_ability"]) < 0.1
        assert profile["irt_eap_with_chapter"]["spearman_with_true_chapter_ability"] > profile["irt_eap_global"]["spearman_with_true_chapter_ability"]
    parity = kt["regimes"]["dynamic_students"]["serving_parity_gru"]
    assert parity["max_abs_difference_torch_vs_numpy"] < 1e-5 and parity["max_abs_difference_chapter_mastery"] < 1e-5
    text = rep["text_difficulty"]
    assert text["gate"]["verdicts"] == decide_text(text)
    assert text["human_rows"] == 9264 and text["pyq_rows_available_for_training"] == 2388 and text["n_rows"] == 9264
    assert set(text["pyq_use_verdict"]) >= {"v21_lr__plus_pyq_formula", "v21_lr__plus_pyq_pseudo", "textcnn__plus_pyq_formula", "textcnn__plus_pyq_pseudo"}
    assert all(v["effect"] in ("helps", "neutral", "hurts") for v in text["pyq_use_verdict"].values())
    chapter = rep["chapter_classification"]
    assert chapter["n_questions"] == 11652 and chapter["gate"]["promoted"] is False and chapter["comparable_to_production_resolver"] is False
    assert all(c["beats_baseline_by_the_gate"] in (True, False) for c in chapter["challengers"].values())

    weights_path = DEEP_DIR / "kt_gru_weights.npz"
    assert "model/deep/kt_gru_weights.npz" in EXTENSION_ARTIFACTS and "model/deep/deep_challengers_report.json" in EXTENSION_ARTIFACTS
    assert verify_extension_registry()["status"] == "VERIFIED"
    w = runtime.load_gru_kt(weights_path)
    rng = np.random.default_rng(0)
    out = runtime.predict_sequence(w, rng.integers(0, 65, (3, 10)), rng.normal(size=(3, 10, 5)), rng.random((3, 10)), (rng.random((3, 10)) > 0.5).astype(float))
    assert np.isfinite(out).all() and out.min() > 0.0 and out.max() < 1.0
    assert w["probe_chapter"].shape == (65,) and w["probe_feats"].shape == (65, 5)
    served = runtime.chapter_mastery(w, runtime.new_state(w, 2))
    assert served.shape == (2, 65) and served.min() > 0.0 and served.max() < 1.0

    prov = build_provenance()
    by_id = {m["id"]: m for m in prov["models"]}
    for model_id in ("deep_text_difficulty", "deep_chapter", "deep_kt", "dense_encoders"):
        assert by_id[model_id]["validated_on_real_students"] is False and by_id[model_id]["limitations"]
    assert by_id["deep_kt"]["basis"] == "built_waiting_for_data" and by_id["dense_encoders"]["basis"] == "built_waiting_for_data"
    assert by_id["deep_text_difficulty"]["basis"] == "fitted_on_real_human_labels" and by_id["deep_chapter"]["basis"] == "fitted_on_real_human_labels"
    assert check_consistency(prov) == []


def ml_suite_50_dense_challenger_plumbing_prompts_and_honest_labels():
    from model.deep.run_dense_challengers import CANDIDATES_TO_CONSIDER, prompts_for, run_one

    assert prompts_for("intfloat/multilingual-e5-small") == ("passage: ", "query: ")
    assert prompts_for("google/embeddinggemma-300m")[0].startswith("title:")
    assert prompts_for("Qwen/Qwen3-Embedding-0.6B")[0] == "" and "Instruct" in prompts_for("Qwen/Qwen3-Embedding-0.6B")[1]
    assert prompts_for("some/unknown-model") == ("", "")
    assert len(CANDIDATES_TO_CONSIDER) >= 5
    out = run_one(None, limit=700)
    assert out["semantic"] is False and out["difficulty"]["encoder_is_semantic"] is False
    assert out["retrieval"]["eval_questions"] > 0 and "stand-in" in out["encoder"]
    assert set(out["difficulty"]["gate"]["verdicts"]) == {"dense_embedding_logreg", "ensemble_v21_plus_dense"}
    assert out["difficulty"]["n_rows"] == 700
