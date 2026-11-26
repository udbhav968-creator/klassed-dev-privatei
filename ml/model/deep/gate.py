import math

PROMOTION_MIN_F1_GAIN = 0.01
PROMOTION_MIN_FOLD_WIN_SHARE = 0.8
KT_MIN_REAL_STUDENTS = 300
KT_MIN_AUC_GAIN = 0.01
KT_MAX_ECE = 0.05
CHALLENGER_BASELINE = "irt_eap_with_chapter"


def min_fold_wins(folds: int) -> int:
    return math.ceil(PROMOTION_MIN_FOLD_WIN_SHARE * folds)


def decide_text(report: dict) -> dict:
    base = report["v21_tfidf_logreg_clean_rows"]
    need = min_fold_wins(len(report["v21_fold_macro_f1"]))
    verdicts = {}
    for name, entry in report["challengers"].items():
        gain = entry["clean_rows"]["macro_f1"] - base["macro_f1"]
        ll_ok = entry["clean_rows"]["log_loss"] <= base["log_loss"]
        wins = entry["fold_macro_f1_wins_vs_v21"]
        ok = gain >= PROMOTION_MIN_F1_GAIN and ll_ok and wins >= need
        verdicts[name] = {
            "macro_f1_gain_on_clean_rows": round(float(gain), 4),
            "log_loss_not_worse": bool(ll_ok),
            "fold_wins": int(wins),
            "fold_wins_needed": int(need),
            "beats_v21_by_the_gate": bool(ok),
        }
    return verdicts


def decide_kt(real_students: int, real_results: dict | None) -> dict:
    if real_students < KT_MIN_REAL_STUDENTS or not real_results:
        return {
            "status": "WAITING_FOR_REAL_DATA",
            "real_students": int(real_students),
            "real_students_needed": KT_MIN_REAL_STUDENTS,
            "promoted": False,
        }
    base = real_results[CHALLENGER_BASELINE]["all"]
    verdicts = {}
    for name in ("gru_kt", "sakt_kt"):
        r = real_results[name]["all"]
        ok = r["auc"] - base["auc"] >= KT_MIN_AUC_GAIN and r["log_loss"] < base["log_loss"] and r["ece"] <= KT_MAX_ECE
        verdicts[name] = {"auc_gain": round(r["auc"] - base["auc"], 4), "log_loss_better": r["log_loss"] < base["log_loss"], "ece_ok": r["ece"] <= KT_MAX_ECE, "passes": bool(ok)}
    status = "PROMOTION_CANDIDATE_NEEDS_REVIEWER" if any(v["passes"] for v in verdicts.values()) else "REJECTED_ON_REAL_DATA"
    return {"status": status, "real_students": int(real_students), "verdicts": verdicts, "promoted": False}
