"""
Export real student attempts from backend DB (SQLite or Postgres) into the exact
CSV schema consumed by ml/model/student_response_training.py.

Usage (from repo root):
    python -m backend.app.export_attempts_for_ml
    python -m backend.app.export_attempts_for_ml --output ml/data/training/student_attempts.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from collections import defaultdict
from sqlalchemy.orm import Session

from .behavioral_psychometrics import match_serving_log_causal
from .database import SessionLocal
from .db_models import ExamSubmission, ServingLog, TestAttempt
from .paths import PROJECT_ROOT

DEFAULT_OUTPUT = PROJECT_ROOT / "ml" / "data" / "training" / "student_attempts.csv"
FIELDNAMES = [
    "student_id",
    "question_id",
    "paper_number",
    "is_correct",
    "time_taken_seconds",
    "timestamp",
    "selected_option",
    "time_spent_ms",
    "visit_count",
    "answer_changes",
    "marked_for_review",
    "predicted_p_at_serve",
    "theta_at_serve",
    "propensity_score",
    "policy_arm",
]


def export_attempts_to_csv(db: Session, output_path: Path = DEFAULT_OUTPUT) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    telemetry_lookup: dict[tuple[str, int, str], dict] = {}
    for sub in db.query(ExamSubmission).all():
        for resp in (sub.responses or []):
            if isinstance(resp, dict) and resp.get("question_id"):
                telemetry_lookup[(sub.student_id, sub.paper_number, resp["question_id"])] = resp

    serving_lists: dict[tuple[str, str], list[ServingLog]] = defaultdict(list)
    for lg in db.query(ServingLog).order_by(ServingLog.served_at, ServingLog.log_id).all():
        serving_lists[(lg.student_id, lg.question_id)].append(lg)

    attempts = (
        db.query(TestAttempt)
        .order_by(TestAttempt.timestamp, TestAttempt.attempt_id)
        .all()
    )
    students: set[str] = set()
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for att in attempts:
            students.add(att.student_id)
            extra = telemetry_lookup.get((att.student_id, att.paper_number, att.question_id), {})
            served = match_serving_log_causal(serving_lists, att.student_id, att.question_id, att.timestamp)
            writer.writerow({
                "student_id": att.student_id,
                "question_id": att.question_id,
                "paper_number": att.paper_number,
                "is_correct": int(bool(att.is_correct)),
                "time_taken_seconds": int(att.time_taken_seconds or 0),
                "timestamp": att.timestamp.isoformat() if att.timestamp else "",
                "selected_option": att.selected_option,
                "time_spent_ms": extra.get("time_spent_ms", int(att.time_taken_seconds or 0) * 1000),
                "visit_count": extra.get("visit_count", 1),
                "answer_changes": extra.get("answer_changes", 0),
                "marked_for_review": int(bool(extra.get("marked_for_review", False))),
                "predicted_p_at_serve": served.predicted_p_correct if served else "",
                "theta_at_serve": served.student_theta_at_serve if served else "",
                "propensity_score": served.propensity_score if served else "",
                "policy_arm": served.policy_arm if served else "",
            })

    return {
        "output_path": str(output_path),
        "rows_exported": len(attempts),
        "unique_students": len(students),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export real DB attempts for ML retraining.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    db = SessionLocal()
    try:
        summary = export_attempts_to_csv(db, args.output)
        print(
            f"Exported {summary['rows_exported']} attempts from "
            f"{summary['unique_students']} students -> {summary['output_path']}"
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
