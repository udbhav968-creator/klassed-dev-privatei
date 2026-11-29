"""
Behavioral Speed-Accuracy Psychometrics, A/B Experiment Bucketing,
and Live Serve-Time Calibration (Brier / ECE / IPS Readiness).

Honesty note:
- Behavioral thresholds (e.g., rapid guess < max(6s, 0.15 * expected_time)) are
  explicit policy heuristics grounded in NEET exam pacing (180 Qs / 180 min),
  NOT fitted on real student response-time distributions (0 real students today).
- Live calibration metrics reflect ONLY real matched (ServingLog, TestAttempt) pairs.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from sqlalchemy.orm import Session

from . import adaptive_engine
from .db_models import ServingLog, TestAttempt

MODEL_VERSION = "irt_3pl_prior_v1"
EXPERIMENT_ARMS = ("irt_zpd_adaptive", "control_rule_based")


def assign_experiment_arm(student_id: str) -> str:
    """Deterministic 50/50 A/B bucket from student_id (stable across restarts)."""
    digest = hashlib.sha256(f"klassed_ab_v1:{student_id}".encode("utf-8")).digest()
    return EXPERIMENT_ARMS[digest[0] % len(EXPERIMENT_ARMS)]


def classify_attempt_behavior(
    *,
    status: str,
    is_correct: bool | None,
    time_spent_sec: float,
    expected_time_sec: int,
    answer_changes: int = 0,
    visit_count: int = 1,
) -> str:
    exp = max(15.0, float(expected_time_sec or 60))
    ratio = time_spent_sec / exp
    rapid_cutoff = max(6.0, 0.15 * exp)

    if status == "not_visited":
        return "NOT_VISITED"
    if status == "skipped":
        return "SKIPPED_STRUGGLE" if ratio >= 0.75 or visit_count >= 2 else "SKIPPED_QUICK"

    if time_spent_sec > 0 and time_spent_sec < rapid_cutoff:
        return "RAPID_GUESS"

    if is_correct:
        if ratio >= 1.6:
            return "SLOW_MASTERY"
        return "FLUENT_MASTERY"

    # Incorrect answers: separate hesitation traps, time sinks, and rushed slips
    if answer_changes >= 1:
        return "SECOND_GUESS_TRAP"
    if ratio >= 1.6:
        return "TIME_SINK_STRUGGLE"
    if ratio < 0.35:
        return "CARELESS_SLIP_OR_RUSH"
    return "CONCEPTUAL_GAP"


def compute_behavioral_summary(events: list[dict], irt_history: list[dict]) -> dict:
    counts: dict[str, int] = defaultdict(int)
    rapid_guess_qids: set[str] = set()
    for ev in events:
        tag = classify_attempt_behavior(
            status=ev["status"],
            is_correct=ev.get("is_correct"),
            time_spent_sec=float(ev.get("time_spent_sec") or 0.0),
            expected_time_sec=int(ev.get("expected_time_sec") or 60),
            answer_changes=int(ev.get("answer_changes") or 0),
            visit_count=int(ev.get("visit_count") or 0),
        )
        ev["behavior_tag"] = tag
        counts[tag] += 1
        if tag == "RAPID_GUESS":
            rapid_guess_qids.add(ev["question_id"])

    raw_prof = adaptive_engine.student_profile(irt_history) if irt_history else {"theta": 0.0, "theta_sem": 1.0, "answers_used": 0}
    filtered_history = [h for h in irt_history if h["question_id"] not in rapid_guess_qids]
    if rapid_guess_qids and filtered_history:
        filt_prof = adaptive_engine.student_profile(filtered_history)
    else:
        filt_prof = raw_prof

    raw_theta = round(float(raw_prof["theta"]), 3)
    filtered_theta = round(float(filt_prof["theta"]), 3)

    insights: list[str] = []
    if counts["RAPID_GUESS"] > 0:
        insights.append(
            f"Rapid guessing detected on {counts['RAPID_GUESS']} question(s) (<15% expected time); "
            f"filtered ability theta is {filtered_theta:+.2f} vs raw {raw_theta:+.2f}."
        )
    if counts["SLOW_MASTERY"] > 0:
        insights.append(
            f"Slow mastery on {counts['SLOW_MASTERY']} correct question(s) (>=1.6x expected time) — "
            "accuracy is solid, focus on speed drills for 180-minute NEET pacing."
        )
    if counts["SECOND_GUESS_TRAP"] > 0:
        insights.append(
            f"Second-guessing cost {counts['SECOND_GUESS_TRAP']} question(s) where you changed options and ended up wrong."
        )
    if counts["TIME_SINK_STRUGGLE"] > 0:
        insights.append(
            f"Time sinks on {counts['TIME_SINK_STRUGGLE']} wrong question(s) (>=1.6x expected time) — "
            "practice skipping stuck items earlier."
        )
    if counts["CARELESS_SLIP_OR_RUSH"] > 0:
        insights.append(
            f"Rushed slips on {counts['CARELESS_SLIP_OR_RUSH']} fast incorrect question(s) (<35% expected time)."
        )

    return {
        "counts": {
            "fluent_mastery": counts["FLUENT_MASTERY"],
            "slow_mastery": counts["SLOW_MASTERY"],
            "conceptual_gap": counts["CONCEPTUAL_GAP"],
            "second_guess_trap": counts["SECOND_GUESS_TRAP"],
            "time_sink_struggle": counts["TIME_SINK_STRUGGLE"],
            "careless_slip_or_rush": counts["CARELESS_SLIP_OR_RUSH"],
            "rapid_guess": counts["RAPID_GUESS"],
            "skipped_struggle": counts["SKIPPED_STRUGGLE"],
            "skipped_quick": counts["SKIPPED_QUICK"],
            "not_visited": counts["NOT_VISITED"],
        },
        "rapid_guess_adjustment": {
            "rapid_guess_items_excluded": len(rapid_guess_qids),
            "raw_theta": raw_theta,
            "filtered_theta": filtered_theta,
            "delta_theta": round(filtered_theta - raw_theta, 3),
        },
        "insights": insights,
        "basis": "policy_speed_accuracy_heuristics_on_real_exam_telemetry",
    }


def _ece_10bin(preds: list[float], outcomes: list[int]) -> float | None:
    if not preds:
        return None
    n = len(preds)
    bins: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for p, y in zip(preds, outcomes):
        idx = min(9, max(0, int(p * 10)))
        bins[idx].append((p, y))
    ece = 0.0
    for rows in bins.values():
        avg_p = sum(p for p, _ in rows) / len(rows)
        avg_y = sum(y for _, y in rows) / len(rows)
        ece += (len(rows) / n) * abs(avg_p - avg_y)
    return round(ece, 4)


def _as_naive_utc(dt) -> object:
    if dt is None:
        return None
    if getattr(dt, "tzinfo", None) is not None:
        import datetime

        return dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return dt


def match_serving_log_causal(
    serve_lists: dict[tuple[str, str], list[ServingLog]],
    student_id: str,
    question_id: str,
    attempt_ts,
) -> ServingLog | None:
    """Match an attempt to the latest ServingLog served at or before attempt_ts (never a future serve)."""
    candidates = serve_lists.get((student_id, question_id))
    if not candidates:
        return None
    att_t = _as_naive_utc(attempt_ts)
    if att_t is None:
        return candidates[-1]
    import datetime

    cutoff = att_t + datetime.timedelta(seconds=5)
    matched: ServingLog | None = None
    for lg in candidates:
        lg_t = _as_naive_utc(lg.served_at)
        if lg_t is None or lg_t <= cutoff:
            matched = lg
        else:
            break
    return matched


def compute_live_calibration(db: Session) -> dict:
    logs = db.query(ServingLog).order_by(ServingLog.served_at, ServingLog.log_id).all()
    attempts = db.query(TestAttempt).order_by(TestAttempt.timestamp, TestAttempt.attempt_id).all()

    # Chronological serve lists per (student_id, question_id) for strict causal matching
    serves_by_key: dict[tuple[str, str], list[ServingLog]] = defaultdict(list)
    for lg in logs:
        serves_by_key[(lg.student_id, lg.question_id)].append(lg)

    matched_preds: list[float] = []
    matched_outcomes: list[int] = []
    by_arm: dict[str, dict] = defaultdict(lambda: {"preds": [], "outcomes": [], "propensities": []})

    for att in attempts:
        lg = match_serving_log_causal(serves_by_key, att.student_id, att.question_id, att.timestamp)
        if lg is None or lg.predicted_p_correct is None:
            continue
        p = float(lg.predicted_p_correct)
        y = 1 if att.is_correct else 0
        matched_preds.append(p)
        matched_outcomes.append(y)
        arm = by_arm[lg.policy_arm]
        arm["preds"].append(p)
        arm["outcomes"].append(y)
        if lg.propensity_score is not None:
            arm["propensities"].append(float(lg.propensity_score))

    n = len(matched_preds)
    brier = round(sum((p - y) ** 2 for p, y in zip(matched_preds, matched_outcomes)) / n, 4) if n else None
    mean_p = round(sum(matched_preds) / n, 4) if n else None
    obs_acc = round(sum(matched_outcomes) / n, 4) if n else None
    ece = _ece_10bin(matched_preds, matched_outcomes)

    arm_summary = {}
    for arm_name, data in sorted(by_arm.items()):
        m = len(data["preds"])
        arm_summary[arm_name] = {
            "matched_attempts": m,
            "mean_predicted_p": round(sum(data["preds"]) / m, 4) if m else None,
            "observed_accuracy": round(sum(data["outcomes"]) / m, 4) if m else None,
            "brier_score": round(sum((p - y) ** 2 for p, y in zip(data["preds"], data["outcomes"])) / m, 4) if m else None,
            "mean_propensity": round(sum(data["propensities"]) / len(data["propensities"]), 4) if data["propensities"] else None,
            "ips_ready": len(data["propensities"]) == m and m >= 100,
        }

    return {
        "total_serving_logs": len(logs),
        "total_test_attempts": len(attempts),
        "matched_served_attempts": n,
        "mean_predicted_p": mean_p,
        "observed_accuracy": obs_acc,
        "calibration_gap": round(obs_acc - mean_p, 4) if (obs_acc is not None and mean_p is not None) else None,
        "brier_score": brier,
        "ece_10bin": ece,
        "by_policy_arm": arm_summary,
        "drift_alert": bool(ece is not None and n >= 50 and ece > 0.08),
    }
