"""
ML endpoints: marks / rank estimate after an attempt, and the honest model-provenance table.

The ML code lives in the repo's `ml/` folder (see docs/ML_INTEGRATION.md). It is imported lazily,
so the backend still starts, and answers 503 with a clear message, if `ml/` or numpy is missing.

Included through adaptive_api.router, so main.py needs no extra line.
"""
from __future__ import annotations

import sys

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from .database import get_db
from .db_models import Student, TestAttempt
from .paths import PROJECT_ROOT

ML_ROOT = PROJECT_ROOT / "ml"
router = APIRouter(tags=["ml"])


def _ml():
    root = str(ML_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        import model.air_estimator as air
        import model.model_provenance as provenance
        import model.syllabus as syllabus
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"ML package unavailable: {type(exc).__name__}: {exc}")
    return air, provenance, syllabus


def _as_response(attempt: TestAttempt) -> dict:
    return {"question_id": attempt.question_id, "is_correct": attempt.is_correct, "time_taken_seconds": attempt.time_taken_seconds}


@router.get("/students/{student_id}/air_estimate")
def air_estimate(
    student_id: str,
    scope: str = Query("latest", pattern="^(latest|all)$"),
    paper_number: int | None = None,
    syllabus_mode: str = "all",
    db: Session = Depends(get_db),
):
    """
    scope=latest (default): the most recent paper is "this attempt", earlier answers are history.
    scope=all: every answer the student has given (last answer per question wins).
    paper_number=N: treat paper N as "this attempt" (overrides scope).
    The rank is only given when the evidence covers Physics, Chemistry and Biology (10 questions each);
    a chapter test borrows the earlier history to reach that.
    """
    if not db.query(Student).filter_by(student_id=student_id).first():
        raise HTTPException(status_code=404, detail="Student not found")
    air, _, syllabus = _ml()
    try:
        mode = syllabus.normalise_syllabus_mode(syllabus_mode)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    rows = db.query(TestAttempt).filter_by(student_id=student_id).order_by(TestAttempt.timestamp, TestAttempt.attempt_id).all()
    if not rows:
        return {**air.build_air_report([], syllabus_mode=mode), "request": {"scope": scope, "paper_number": None, "attempt_rows": 0}}
    if paper_number is None and scope == "all":
        report = air.build_air_report([_as_response(a) for a in rows], syllabus_mode=mode)
        return {**report, "request": {"scope": "all", "paper_number": None, "attempt_rows": len(rows)}}
    target = paper_number if paper_number is not None else rows[-1].paper_number
    current = [_as_response(a) for a in rows if a.paper_number == target]
    if not current:
        raise HTTPException(status_code=404, detail="No attempt found for this paper number")
    history = [_as_response(a) for a in rows if a.paper_number != target]
    report = air.build_air_report(current, history, syllabus_mode=mode)
    return {**report, "request": {"scope": "paper" if paper_number is not None else "latest", "paper_number": target, "attempt_rows": len(rows)}}


@router.get("/mlops/model_provenance")
def model_provenance():
    _, provenance, _ = _ml()
    prov = provenance.build_provenance()
    problems = provenance.check_consistency(prov)
    return {**prov, "problems": problems, "passed": not problems}
