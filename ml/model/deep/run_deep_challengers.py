import argparse
import csv
import json
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np

from .common import get_device, torch_available
from .gate import decide_kt
from .run_dense_challengers import CANDIDATES_TO_CONSIDER, REPORT_PATH as DENSE_REPORT_PATH

MODEL_DIR = Path(__file__).resolve().parents[1]
DEEP_DIR = MODEL_DIR / "deep"
REPORT_PATH = DEEP_DIR / "deep_challengers_report.json"
GRU_WEIGHTS_PATH = DEEP_DIR / "kt_gru_weights.npz"
SCALING_SIZES = (500, 1500, 4000)
REAL_ATTEMPTS_CSV = MODEL_DIR.parent / "data" / "training" / "student_attempts.csv"


def real_attempt_stats() -> tuple[int, int]:
    if not REAL_ATTEMPTS_CSV.exists():
        return 0, 0
    with REAL_ATTEMPTS_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    students = {r.get("student_id") for r in rows if r.get("student_id")}
    return len(students), len(rows)


def serving_parity(model, table: dict, test: dict) -> dict:
    from . import numpy_runtime as runtime
    from .kt_baselines import probe_table
    from .kt_models import chapter_mastery_from_model, predict_probs, to_tensors

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "w.npz"
        runtime.export_gru_kt(model, path)
        weights = runtime.load_gru_kt(path)
    t = to_tensors(table, test)
    torch_p = predict_probs(model, t)
    numpy_p = runtime.predict_sequence(
        weights, t["chapter"].numpy(), t["feats"].numpy().astype(np.float64), t["gap"].numpy().astype(np.float64), t["correct"].numpy().astype(np.float64)
    )
    probes = probe_table(table)
    few = {k: v[:6] for k, v in test.items()}
    ft = to_tensors(table, few)
    state = runtime.final_state(
        weights, ft["chapter"].numpy(), ft["feats"].numpy().astype(np.float64), ft["gap"].numpy().astype(np.float64), ft["correct"].numpy().astype(np.float64)
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "w.npz"
        runtime.export_gru_kt(model, path, probes)
        with_probes = runtime.load_gru_kt(path)
    return {
        "max_abs_difference_torch_vs_numpy": float(np.abs(torch_p - numpy_p).max()),
        "predictions_compared": int(torch_p.size),
        "max_abs_difference_chapter_mastery": float(np.abs(runtime.chapter_mastery(with_probes, state) - chapter_mastery_from_model(model, table, few, probes)).max()),
    }


def run_knowledge_tracing(n_students: int = 1500, length: int = 100, epochs: int = 18, seed: int = 0, save_weights: bool = True, log=print, scaling: bool = False) -> dict:
    from . import numpy_runtime as runtime
    from .kt_baselines import probe_table
    from .kt_models import run_regime
    from .synthetic_students import build_item_table, make_dataset

    table = build_item_table()
    regimes = {}
    for name, dynamic in (("static_students", False), ("dynamic_students", True)):
        data = make_dataset(table, n_students, length, seed, dynamic)
        out = run_regime(table, data, epochs, seed, log)
        res = out["results"]
        base = res["irt_eap_with_chapter"]["all"]["auc"]
        oracle = res["oracle_true_probability"]["all"]["auc"]
        entry = {
            "n_students": n_students,
            "interactions_per_student": length,
            "learning_and_forgetting": dynamic,
            "results": res,
            "auc_gain_over_irt_eap_with_chapter": {k: round(res[k]["all"]["auc"] - base, 4) for k in ("gru_kt", "sakt_kt", "feature_logistic_regression")},
            "auc_gap_to_oracle": {k: round(oracle - res[k]["all"]["auc"], 4) for k in ("gru_kt", "sakt_kt", "irt_eap_with_chapter")},
        }
        if dynamic:
            entry["serving_parity_gru"] = serving_parity(out["models"]["gru"], table, out["test_part"])
            if save_weights:
                runtime.export_gru_kt(out["models"]["gru"], GRU_WEIGHTS_PATH, probe_table(table))
        regimes[name] = entry
    static_gain = max(regimes["static_students"]["auc_gain_over_irt_eap_with_chapter"][k] for k in ("gru_kt", "sakt_kt"))
    dynamic_gain = max(regimes["dynamic_students"]["auc_gain_over_irt_eap_with_chapter"][k] for k in ("gru_kt", "sakt_kt"))
    return {
        "data": "SIMULATED students generated from the bank's own IRT parameters (3PL) with practice gains and forgetting; no real student exists",
        "regimes": regimes,
        "sanity": {
            "best_deep_auc_gain_when_there_is_nothing_to_learn": round(static_gain, 4),
            "best_deep_auc_gain_when_students_learn_and_forget": round(dynamic_gain, 4),
            "expected": "about zero or below for static students, because a deep model must not beat the true model of a static world; for dynamic students the gain shows whether the model learned the dynamics",
        },
        "scaling": run_scaling(length=length, seed=seed, log=log) if scaling else None,
        "gate": decide_kt(real_attempt_stats()[0], None),
        "meaning": "checks that the code learns real structure and does not leak the answer; it says nothing about accuracy on real students",
    }


def run_scaling(sizes=SCALING_SIZES, length: int = 100, epochs: int = 10, seed: int = 0, log=print) -> dict:
    from .kt_baselines import irt_chapter_mastery, irt_eap_predictions, probe_table, profile_metrics, score
    from .kt_models import chapter_mastery_from_model, predict_probs, to_tensors, train_kt
    from .synthetic_students import build_item_table, simulate, split_items

    table = build_item_table()
    cold = split_items(table, 0.15, seed + 7)
    test = simulate(table, 360, length, seed + 3, True, cold, 0.25)
    val = simulate(table, 200, length, seed + 2, True, cold, 0.0)
    probes = probe_table(table)
    irt = irt_eap_predictions(table, test, True)
    reference = {
        "auc": score(irt, test)["auc"],
        "log_loss": score(irt, test)["log_loss"],
        "chapter_profile": profile_metrics(irt_chapter_mastery(table, test, probes, True), test["theta_final"], test["counts_final"]),
    }
    curve = {}
    for n in sizes:
        train = simulate(table, n, length, seed + 1000 + n, True, cold, 0.0)
        curve[str(n)] = {}
        for kind in ("gru", "sakt"):
            log(f"scaling: {kind} on {n} training students")
            model = train_kt(kind, table, train, val, epochs, seed, None)
            scored = score(predict_probs(model, to_tensors(table, test)), test)
            curve[str(n)][kind] = {
                "auc": scored["auc"],
                "log_loss": scored["log_loss"],
                "chapter_profile": profile_metrics(chapter_mastery_from_model(model, table, test, probes), test["theta_final"], test["counts_final"]),
            }
    return {
        "question": "does a deep tracer overtake the IRT estimator with chapter ability when it gets more training students? (dynamic simulated students)",
        "test_students": 360,
        "epochs_max": epochs,
        "irt_eap_with_chapter": reference,
        "deep_by_training_students": curve,
    }


def assemble_report(text_report: dict | None, kt_report: dict | None, chapter_report: dict | None = None) -> dict:
    import numpy

    versions = {"python": platform.python_version(), "numpy": numpy.__version__}
    if torch_available():
        import torch

        versions["torch"] = torch.__version__
        versions["device"] = str(get_device())
    dense_block: dict = {
        "status": "NOT_MEASURED_IN_THIS_REPORT",
        "reason": "pretrained encoder weights come from a model hub that the build environment could not reach",
        "how_to_run": "python -m model.deep.run_dense_challengers --models intfloat/multilingual-e5-small BAAI/bge-small-en-v1.5 BAAI/bge-m3",
        "models_worth_trying": list(CANDIDATES_TO_CONSIDER),
    }
    if DENSE_REPORT_PATH.exists():
        dense_raw = json.loads(DENSE_REPORT_PATH.read_text(encoding="utf-8"))
        sem = [r for r in dense_raw.get("results", []) if r.get("semantic")]
        if sem:
            dense_block = {
                "status": "MEASURED_ON_GPU",
                "report_path": DENSE_REPORT_PATH.name,
                "models_evaluated": [
                    {
                        "encoder": r["encoder"],
                        "retrieval_top1": r["retrieval"]["top1_chapter_accuracy"],
                        "retrieval_top3": r["retrieval"]["top3_chapter_accuracy"],
                        "difficulty_macro_f1": r["difficulty"]["challengers"]["dense_embedding_logreg"]["all_rows"]["macro_f1"],
                    }
                    for r in sem
                ],
            }
    return {
        "generated_by": "python -m model.deep.run_deep_challengers",
        "environment": versions,
        "no_challenger_is_promoted": True,
        "text_difficulty": text_report,
        "chapter_classification": chapter_report,
        "knowledge_tracing": kt_report,
        "dense_encoders": dense_block,
        "real_students": real_attempt_stats()[0],
        "real_student_attempts": real_attempt_stats()[1],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-report", default=None)
    parser.add_argument("--chapter-report", default=None)
    parser.add_argument("--skip-chapter", action="store_true")
    parser.add_argument("--skip-text", action="store_true")
    parser.add_argument("--skip-kt", action="store_true")
    parser.add_argument("--students", type=int, default=1500)
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args(argv)
    if not torch_available():
        print("PyTorch is not installed: pip install -r model/deep/requirements-deep.txt")
        return 2
    text = None
    if args.text_report:
        text = json.loads(Path(args.text_report).read_text(encoding="utf-8"))
    elif not args.skip_text:
        from .difficulty_pyq import run_difficulty_with_pyq

        text = run_difficulty_with_pyq()
    chapter = None
    if args.chapter_report:
        chapter = json.loads(Path(args.chapter_report).read_text(encoding="utf-8"))
    elif not args.skip_chapter:
        from .chapter_challenger import run_chapter_challengers

        chapter = run_chapter_challengers()
    kt = None if args.skip_kt else run_knowledge_tracing(n_students=args.students, epochs=args.epochs, scaling=True)
    report = assemble_report(text, kt, chapter)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {REPORT_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
