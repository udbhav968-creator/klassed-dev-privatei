"""
HTTP adapter for the adaptive test and the topic-wise test.

Include it from main.py with two lines (nothing else in main.py changes; the ML endpoints in ml_api.py ride along):
    from .adaptive_api import router as adaptive_router
    app.include_router(adaptive_router)

Full-length papers keep using GET /students/{id}/next_paper (paper_generator.py, unchanged).
"""
from __future__ import annotations

from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import distinct, func
from sqlalchemy.orm import Session

from . import adaptive_engine, behavioral_psychometrics, ml_api, schemas, topic_pool
from .database import get_db
from .db_models import Question, ServingLog, Student, StudentTopicState, TestAttempt, Topic

router = APIRouter(tags=["adaptive"])
router.include_router(ml_api.router)


def load_pools(db: Session) -> dict[str, list[dict]]:
    pools: dict[str, list[dict]] = defaultdict(list)
    for qid, topic_id, difficulty in db.query(Question.question_id, Question.topic_id, Question.difficulty).all():
        pools[topic_id].append({"question_id": qid, "topic_id": topic_id, "tier": difficulty})
    return pools


def load_history(db: Session, student_id: str) -> list[dict]:
    rows = (
        db.query(TestAttempt.question_id, TestAttempt.is_correct, Question.topic_id, Question.difficulty)
        .join(Question, TestAttempt.question_id == Question.question_id)
        .filter(TestAttempt.student_id == student_id)
        .order_by(TestAttempt.timestamp, TestAttempt.attempt_id)
        .all()
    )
    return [{"question_id": q, "is_correct": bool(ok), "topic_id": t, "tier": d} for q, ok, t, d in rows]


def load_exposure(db: Session) -> tuple[dict[str, int], int]:
    students = db.query(func.count(distinct(TestAttempt.student_id))).scalar() or 0
    rows = db.query(TestAttempt.question_id, func.count(distinct(TestAttempt.student_id))).group_by(TestAttempt.question_id).all()
    return {q: n for q, n in rows}, students


def _require_student(db: Session, student_id: str) -> None:
    if not db.query(Student).filter_by(student_id=student_id).first():
        raise HTTPException(status_code=404, detail="Student not found")


def _as_question_out(db: Session, picks: list[dict]) -> list[dict]:
    ids = [p["question_id"] for p in picks]
    rows = {q.question_id: q for q in db.query(Question).filter(Question.question_id.in_(ids)).all()}
    subject = {t.topic_id: t.subject for t in db.query(Topic).all()}
    return [
        {
            "question_id": q.question_id,
            "topic_id": q.topic_id,
            "difficulty": q.difficulty,
            "text": q.text,
            "options": q.options,
            "subject": subject.get(q.topic_id),
        }
        for qid in ids
        if (q := rows.get(qid)) is not None
    ]


def _log_served_items(
    db: Session,
    student_id: str,
    paper_mode: str,
    picks: list[dict],
    fallback_theta: float | None = None,
) -> None:
    if not picks:
        return
    arm = f"{paper_mode}:{behavioral_psychometrics.assign_experiment_arm(student_id)}"
    for p in picks:
        pred_p = p.get("predicted_p")
        theta_t = p.get("topic_theta", fallback_theta)
        if pred_p is None and theta_t is not None:
            a, b, c, _ = adaptive_engine.item_params(p["question_id"], p.get("tier", "medium"))
            pred_p = round(float(adaptive_engine.p_correct(theta_t, a, b, c)), 4)
        db.add(ServingLog(
            student_id=student_id,
            paper_mode=paper_mode,
            policy_arm=arm,
            question_id=p["question_id"],
            topic_id=p["topic_id"],
            difficulty=p.get("tier") or p.get("difficulty") or "medium",
            predicted_p_correct=float(pred_p) if pred_p is not None else None,
            student_theta_at_serve=float(theta_t) if theta_t is not None else None,
            propensity_score=float(p["propensity"]) if p.get("propensity") is not None else None,
            model_version=behavioral_psychometrics.MODEL_VERSION,
        ))
    db.commit()


@router.get("/students/{student_id}/adaptive_paper", response_model=list[schemas.QuestionOut])
def adaptive_paper(student_id: str, length: int = Query(adaptive_engine.DEFAULT_LENGTH, ge=5, le=90), db: Session = Depends(get_db)):
    _require_student(db, student_id)
    exposure, n_students = load_exposure(db)
    result = adaptive_engine.build_adaptive_paper(load_pools(db), load_history(db, student_id), length=length, exposure=exposure, exposure_students=n_students)
    if not result["picks"]:
        raise HTTPException(status_code=409, detail="No questions available for an adaptive paper")
    _log_served_items(db, student_id, "adaptive", result["picks"], fallback_theta=result["profile"]["theta"])
    return _as_question_out(db, result["picks"])


@router.get("/students/{student_id}/adaptive_paper/explain")
def adaptive_paper_explain(student_id: str, length: int = Query(adaptive_engine.DEFAULT_LENGTH, ge=5, le=90), db: Session = Depends(get_db)):
    _require_student(db, student_id)
    exposure, n_students = load_exposure(db)
    result = adaptive_engine.build_adaptive_paper(load_pools(db), load_history(db, student_id), length=length, exposure=exposure, exposure_students=n_students)
    return {
        "profile": result["profile"],
        "allocation": result["allocation"],
        "repeats": result["repeats"],
        "short_by": result["short_by"],
        "basis": result["basis"],
        "picks": [{k: p[k] for k in ("question_id", "topic_id", "tier", "predicted_p", "information", "repeat")} for p in result["picks"]],
    }


@router.get("/students/{student_id}/topic_paper", response_model=list[schemas.QuestionOut])
def topic_paper(
    student_id: str,
    topic_id: str,
    subject: str | None = None,
    length: int = Query(topic_pool.DEFAULT_TOPIC_LENGTH, ge=5, le=60),
    db: Session = Depends(get_db),
):
    _require_student(db, student_id)
    resolved_topic_id = topic_id
    if not db.query(Topic).filter_by(topic_id=resolved_topic_id).first():
        candidate = None
        if subject:
            candidate = db.query(Topic).filter_by(topic_id=f"{topic_id} ({subject})").first()
        if candidate is None:
            candidate = db.query(Topic).filter(Topic.topic_id.like(f"{topic_id} (%)")).order_by(Topic.topic_id).first()
        if candidate is None:
            raise HTTPException(status_code=404, detail="Topic not found")
        resolved_topic_id = candidate.topic_id
    pool = load_pools(db).get(resolved_topic_id, [])
    if not pool:
        raise HTTPException(status_code=409, detail="This topic has no questions yet")
    state = db.query(StudentTopicState).filter_by(student_id=student_id, topic_id=resolved_topic_id).first()
    history = load_history(db, student_id)
    seen_order = [h["question_id"] for h in history if h["topic_id"] == resolved_topic_id]
    recent = [h["is_correct"] for h in history if h["topic_id"] == resolved_topic_id]
    level = topic_pool.effective_level(state.level if state else "basic", recent)
    result = topic_pool.build_topic_paper(pool, level, length=length, seen_order=seen_order)
    prof = adaptive_engine.student_profile(history)
    t_theta = prof["topic_theta"].get(resolved_topic_id, (prof["theta"],))[0]
    propensity = round(min(1.0, len(result["picks"]) / max(1, len(pool))), 4)
    picks_with_prop = [{**p, "propensity": propensity} for p in result["picks"]]
    _log_served_items(db, student_id, "topic", picks_with_prop, fallback_theta=t_theta)
    return _as_question_out(db, result["picks"])


@router.get("/topics/pool_summary")
def topics_pool_summary(length: int = Query(topic_pool.DEFAULT_TOPIC_LENGTH, ge=5, le=60), db: Session = Depends(get_db)):
    rows = topic_pool.pool_summary(load_pools(db), length=length)
    subject = {t.topic_id: t.subject for t in db.query(Topic).all()}
    return [{**row, "subject": subject.get(row["topic_id"])} for row in rows]
