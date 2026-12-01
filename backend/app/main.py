"""
Klassed NEET Adaptive Engine — backend API.

Run locally with:
    uvicorn app.main:app --reload

Endpoints:
    POST /auth/signup             -> create a real student account
    POST /auth/login              -> authenticate an existing account
    POST /students/{id}/onboarding -> record class + target NEET year
    GET  /students/{id}/initial-assessment
                                   -> load the mandatory first assessment
    POST /students/{id}/initial-assessment/submit
                                   -> score and complete the first assessment
    POST /submit_attempt          -> score one answer, update state + pace
    GET  /students/{id}/state     -> current per-topic mastery + pace
    GET  /students/{id}/next_paper -> generate the next adaptive paper
    GET  /students/{id}/papers/{paper_number}/review
                                   -> score + correct answers for a
                                      paper the student has already
                                      fully attempted (post-exam only)

NOTE: this file assumes you may already have CORS / other routers wired
into your local main.py. Merge new sections in rather than overwriting
wholesale if it has diverged — see the handover notes.
"""
import datetime
import os
from contextlib import asynccontextmanager

import re
from urllib.parse import unquote

from fastapi import FastAPI, Depends, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import schemas, auth
from .access_tokens import is_allowed, issue_token
from .analytics import build_analytics
from .database import get_db, init_db
from .db_models import (
    ExamSubmission,
    InitialAssessment,
    Question,
    Student,
    StudentTopicState,
    TestAttempt,
)
from .state_machine import process_answer
from .time_tracking import update_pace
from .paper_generator import generate_initial_assessment, generate_paper, get_topic_subjects
from .adaptive_api import router as adaptive_router

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Klassed NEET Adaptive Engine", lifespan=lifespan)

# Allow the Vite dev server (and any other local frontend origin) to call
# this API from the browser. In production, set CORS_ALLOW_ORIGINS to a
# comma-separated allowlist (e.g. "https://app.klassed.in").
_STUDENT_PATH = re.compile(r"^/students/([^/]+)(?:/|$)")


async def _student_access(request: Request, call_next):
    match = _STUDENT_PATH.match(request.url.path)
    if match and request.method != "OPTIONS" and not is_allowed(unquote(match.group(1)), request.headers.get("authorization")):
        return JSONResponse(status_code=401, content={"detail": "Please sign in again to continue."})
    return await call_next(request)


# Registered before CORS so CORS stays the outer layer and 401s still carry CORS headers.
app.add_middleware(BaseHTTPMiddleware, dispatch=_student_access)

_cors_env = [o.strip() for o in os.environ.get("CORS_ALLOW_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_env,
    allow_origin_regex=None if _cors_env else r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(adaptive_router)

# --- auth / onboarding ---

def _session(student) -> dict:
    out = schemas.StudentOut.model_validate(student).model_dump()
    out["access_token"] = issue_token(student.student_id)
    return out


@app.post("/auth/signup", response_model=schemas.StudentSessionOut)
def signup(payload: schemas.SignupIn, db: Session = Depends(get_db)):
    return _session(auth.signup(db, payload.name, payload.email, payload.password))


@app.post("/auth/login", response_model=schemas.StudentSessionOut)
def login(payload: schemas.LoginIn, db: Session = Depends(get_db)):
    return _session(auth.login(db, payload.email, payload.password))


@app.post("/students/{student_id}/onboarding", response_model=schemas.StudentOut)
def complete_onboarding(student_id: str, payload: schemas.OnboardingIn, db: Session = Depends(get_db)):
    student = db.query(Student).filter_by(student_id=student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    return auth.complete_onboarding(db, student, payload.class_level, payload.target_neet_year)


@app.get("/students/{student_id}", response_model=schemas.StudentOut)
def get_student(student_id: str, db: Session = Depends(get_db)):
    student = db.query(Student).filter_by(student_id=student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    return student


# --- adaptive engine (unchanged) ---

TIER_ORDER = ("basic", "medium", "advanced")
# Per-answer rules live in state_machine.py. These cap how far a topic can
# move inside ONE paper submission, in either direction: a student who clears
# basics sees medium next time instead of jumping to advanced, and a student
# who fails hard questions sees medium next time (then basic only if medium is
# also failed) instead of dropping straight to basic.
MAX_TIER_STEPS_UP_PER_SUBMISSION = 1
MAX_TIER_STEPS_DOWN_PER_SUBMISSION = 1


def _require_student(db: Session, student_id: str) -> None:
    if not db.query(Student).filter_by(student_id=student_id).first():
        raise HTTPException(status_code=404, detail="Student not found")


def _topic_levels(db: Session, student_id: str) -> dict[str, str]:
    return {s.topic_id: s.level for s in db.query(StudentTopicState).filter_by(student_id=student_id)}


def _cap_level_changes(db: Session, student_id: str, before: dict[str, str]) -> None:
    db.flush()
    for state in db.query(StudentTopicState).filter_by(student_id=student_id):
        start = TIER_ORDER.index(before.get(state.topic_id, "basic"))
        now = TIER_ORDER.index(state.level) if state.level in TIER_ORDER else start
        if now - start > MAX_TIER_STEPS_UP_PER_SUBMISSION:
            state.level = TIER_ORDER[start + MAX_TIER_STEPS_UP_PER_SUBMISSION]
            state.streak = 0
            state.last_3_results = []
        elif start - now > MAX_TIER_STEPS_DOWN_PER_SUBMISSION:
            state.level = TIER_ORDER[start - MAX_TIER_STEPS_DOWN_PER_SUBMISSION]
            state.streak = 0
            state.last_3_results = []


@app.post("/submit_attempt")
def submit_attempt(
    attempt: schemas.AttemptIn,
    db: Session = Depends(get_db),
    authorization: str | None = Header(default=None),
):
    if not is_allowed(attempt.student_id, authorization):
        raise HTTPException(status_code=401, detail="Please sign in again to continue.")
    if (attempt.selected_option or "").strip().lower() not in {"a", "b", "c", "d"}:
        raise HTTPException(status_code=422, detail="Invalid answer option")
    _require_student(db, attempt.student_id)
    question = db.query(Question).filter_by(question_id=attempt.question_id).first()
    if not question:
        raise HTTPException(status_code=404, detail="Question not found")

    result = _record_attempt(attempt, question, db)
    db.commit()
    return result


def _record_attempt(
    attempt: schemas.AttemptIn,
    question: Question,
    db: Session,
    *,
    ignore_answer_case: bool = False,
) -> dict:
    is_correct = (attempt.selected_option or "").strip().lower() == (question.correct_answer or "").strip().lower()
    # log the raw attempt
    db.add(TestAttempt(
        student_id=attempt.student_id,
        question_id=attempt.question_id,
        paper_number=attempt.paper_number,
        is_correct=is_correct,
        time_taken_seconds=attempt.time_taken_seconds,
        selected_option=attempt.selected_option,
    ))

    # fetch or create this student's state for this topic
    state = (
        db.query(StudentTopicState)
        .filter_by(student_id=attempt.student_id, topic_id=question.topic_id)
        .first()
    )
    if not state:
        state = StudentTopicState(
            student_id=attempt.student_id,
            topic_id=question.topic_id,
            level="basic",
            streak=0,
            last_3_results=[],
        )
        db.add(state)
        db.flush([state])

    # two independent updates — accuracy drives level, time drives pace
    process_answer(state, is_correct)
    update_pace(state, is_correct, attempt.time_taken_seconds, question.difficulty)

    return {"is_correct": is_correct, "new_level": state.level, "pace_flag": state.pace_flag}


@app.get("/students/{student_id}/state", response_model=list[schemas.TopicStateOut])
def get_student_state(student_id: str, db: Session = Depends(get_db)):
    return db.query(StudentTopicState).filter_by(student_id=student_id).all()


@app.get("/students/{student_id}/next_paper", response_model=list[schemas.QuestionOut])
def next_paper(student_id: str, db: Session = Depends(get_db)):
    subject_by_topic = get_topic_subjects(db)
    paper = generate_paper(db, student_id, subject_by_topic=subject_by_topic)
    if paper and db.query(Student).filter_by(student_id=student_id).first():
        from collections import Counter
        from . import adaptive_api, adaptive_engine

        history = adaptive_api.load_history(db, student_id)
        prof = adaptive_engine.student_profile(history)
        picked_per_topic = Counter(q.topic_id for q in paper)
        pool_per_topic = {
            tid: cnt
            for tid, cnt in db.query(Question.topic_id, func.count(Question.question_id))
            .group_by(Question.topic_id)
            .all()
        }
        picks = [
            {
                "question_id": q.question_id,
                "topic_id": q.topic_id,
                "tier": q.difficulty,
                "topic_theta": prof["topic_theta"].get(q.topic_id, (prof["theta"],))[0],
                "propensity": round(min(1.0, picked_per_topic[q.topic_id] / max(1, pool_per_topic.get(q.topic_id, 1))), 4),
            }
            for q in paper
        ]
        adaptive_api._log_served_items(db, student_id, "full_cbt", picks, fallback_theta=prof["theta"])
    return [_paper_question(question, subject_by_topic) for question in paper]


def _paper_question(question: Question, subject_by_topic: dict[str, str]) -> schemas.QuestionOut:
    return schemas.QuestionOut(
        question_id=question.question_id,
        topic_id=question.topic_id,
        difficulty=question.difficulty,
        text=question.text,
        options=question.options,
        subject=subject_by_topic.get(question.topic_id),
    )


def _exam_response(question_id: str, answer: schemas.InitialAssessmentAnswerIn | None) -> dict:
    milliseconds = answer.time_spent_ms if answer else None
    if milliseconds is None:
        milliseconds = max(0, answer.time_taken_seconds) * 1000 if answer else 0
    entry = {
        "question_id": question_id,
        "selected_option": answer.selected_option.lower() if answer and answer.selected_option else None,
        "time_spent_ms": milliseconds,
    }
    if answer is not None:
        if answer.was_visited is not None:
            entry["was_visited"] = answer.was_visited
        if answer.visit_count is not None:
            entry["visit_count"] = answer.visit_count
        if answer.answer_changes is not None:
            entry["answer_changes"] = answer.answer_changes
        if answer.marked_for_review is not None:
            entry["marked_for_review"] = answer.marked_for_review
    return entry


def _reserve_exam_submission(db: Session, submission: ExamSubmission) -> tuple[ExamSubmission, bool]:
    existing = db.get(ExamSubmission, submission.submission_id)
    if existing is None:
        db.add(submission)
        try:
            db.flush([submission])
            return submission, True
        except IntegrityError:
            db.rollback()
            existing = db.get(ExamSubmission, submission.submission_id)
            if existing is None:
                raise
    if existing.student_id != submission.student_id:
        raise HTTPException(status_code=409, detail="Submission ID is already in use")
    return existing, False


@app.post("/students/{student_id}/papers/submit", response_model=schemas.PaperReviewOut)
def submit_full_paper(student_id: str, payload: schemas.FullPaperSubmitIn, db: Session = Depends(get_db)):
    _require_student(db, student_id)
    levels_before = _topic_levels(db, student_id)
    submission, created = _reserve_exam_submission(db, ExamSubmission(
        submission_id=str(payload.submission_id),
        student_id=student_id,
        paper_number=payload.paper_number,
        responses=[_exam_response(answer.question_id, answer) for answer in payload.answers],
    ))
    if not created:
        return paper_review(student_id, submission.paper_number, db)

    question_ids = [response["question_id"] for response in submission.responses]
    if len(set(question_ids)) != len(question_ids):
        raise HTTPException(status_code=422, detail="A question appears more than once in the paper")
    questions = {
        question.question_id: question
        for question in db.query(Question).filter(Question.question_id.in_(question_ids))
    }
    if len(questions) != len(question_ids):
        raise HTTPException(status_code=422, detail="The paper contains an unknown question")

    last_attempt = db.query(func.max(TestAttempt.paper_number)).filter_by(student_id=student_id).scalar() or 0
    last_submission = db.query(func.max(ExamSubmission.paper_number)).filter(
        ExamSubmission.student_id == student_id,
        ExamSubmission.submission_id != submission.submission_id,
    ).scalar() or 0
    submission.paper_number = max(payload.paper_number, last_attempt + 1, last_submission + 1)
    for response in submission.responses:
        option = response["selected_option"]
        if option is None:
            continue
        if option not in {"a", "b", "c", "d"}:
            raise HTTPException(status_code=422, detail="Invalid answer option")
        _record_attempt(schemas.AttemptIn(
            student_id=student_id,
            question_id=response["question_id"],
            paper_number=submission.paper_number,
            selected_option=option,
            time_taken_seconds=max(1, (response["time_spent_ms"] + 500) // 1000),
        ), questions[response["question_id"]], db, ignore_answer_case=True)

    _cap_level_changes(db, student_id, levels_before)
    db.commit()
    return paper_review(student_id, submission.paper_number, db)


def _initial_assessment_response(
    assessment: InitialAssessment,
    db: Session,
) -> dict:
    questions = []
    if assessment.question_ids:
        rows = (
            db.query(Question)
            .filter(Question.question_id.in_(assessment.question_ids))
            .all()
        )
        subject_by_topic = get_topic_subjects(db)
        by_id = {question.question_id: question for question in rows}
        questions = [
            _paper_question(question, subject_by_topic)
            for question_id in assessment.question_ids
            if (question := by_id.get(question_id)) is not None
        ]

    return {
        "status": assessment.status,
        "total_questions": 180 if assessment.status != "not_required" else 0,
        "answered_count": assessment.answered_count,
        "correct_count": assessment.correct_count,
        "score_percent": assessment.score_percent,
        "questions": questions,
    }


@app.get(
    "/students/{student_id}/initial-assessment",
    response_model=schemas.InitialAssessmentOut,
)
def initial_assessment(student_id: str, db: Session = Depends(get_db)):
    assessment = (
        db.query(InitialAssessment)
        .filter_by(student_id=student_id)
        .first()
    )
    if not assessment:
        return {
            "status": "not_required",
            "total_questions": 0,
            "answered_count": 0,
            "correct_count": 0,
            "score_percent": None,
            "questions": [],
        }

    if assessment.status == "eligible":
        paper = generate_initial_assessment(db, student_id)
        assessment.question_ids = [question.question_id for question in paper]
        assessment.status = "in_progress"
        db.commit()

    return _initial_assessment_response(assessment, db)


@app.post(
    "/students/{student_id}/initial-assessment/submit",
    response_model=schemas.InitialAssessmentOut,
)
def submit_initial_assessment(
    student_id: str,
    payload: schemas.InitialAssessmentSubmitIn,
    db: Session = Depends(get_db),
):
    assessment = (
        db.query(InitialAssessment)
        .filter_by(student_id=student_id)
        .first()
    )
    if not assessment or assessment.status not in {"in_progress", "completed"}:
        raise HTTPException(status_code=409, detail="No active initial assessment")
    if assessment.status == "completed":
        return _initial_assessment_response(assessment, db)

    submitted_ids = [answer.question_id for answer in payload.answers]
    if len(submitted_ids) != len(set(submitted_ids)):
        raise HTTPException(
            status_code=422,
            detail="A question appears more than once in the submission",
        )

    question_ids = set(assessment.question_ids or [])
    answers_by_id = {
        answer.question_id: answer
        for answer in payload.answers
        if answer.question_id in question_ids
    }
    responses = {
        question_id: _exam_response(question_id, answers_by_id.get(question_id))
        for question_id in assessment.question_ids or []
    }
    for response in responses.values():
        opt = response["selected_option"]
        if opt is not None and opt not in {"a", "b", "c", "d"}:
            raise HTTPException(status_code=422, detail="Invalid answer option")
    _, created = _reserve_exam_submission(db, ExamSubmission(
        submission_id=f"initial:{assessment.assessment_id}",
        student_id=student_id,
        paper_number=assessment.assessment_id,
        initial_assessment_id=assessment.assessment_id,
        responses=list(responses.values()),
    ))
    if not created:
        return _initial_assessment_response(assessment, db)
    questions = (
        db.query(Question)
        .filter(Question.question_id.in_(question_ids))
        .all()
    )
    correct_count = answered_count = 0
    levels_before = _topic_levels(db, student_id)

    for question in questions:
        response = responses[question.question_id]
        option = response["selected_option"]
        if option is None:
            continue

        result = _record_attempt(schemas.AttemptIn(
            student_id=student_id,
            question_id=question.question_id,
            paper_number=assessment.assessment_id,
            time_taken_seconds=(response["time_spent_ms"] + 500) // 1000,
            selected_option=option,
        ), question, db, ignore_answer_case=True)
        answered_count += 1
        correct_count += int(result["is_correct"])

    _cap_level_changes(db, student_id, levels_before)
    assessment.answered_count = answered_count
    assessment.correct_count = correct_count
    assessment.score_percent = round(correct_count / len(question_ids) * 100, 1) if question_ids else 0.0
    assessment.status = "completed"
    assessment.completed_at = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

    db.commit()
    return _initial_assessment_response(assessment, db)


@app.get("/students/{student_id}/papers/{paper_number}/review", response_model=schemas.PaperReviewOut)
def paper_review(student_id: str, paper_number: int, db: Session = Depends(get_db)):
    """
    Post-exam review only. This deliberately does NOT exist as a way to
    peek at answers mid-paper — it joins TestAttempt (what the student
    already submitted) with Question (to pull the correct_answer), so it
    only ever reveals the key for questions the student has already
    answered in that paper.
    """
    rows = (
        db.query(TestAttempt, Question)
        .join(Question, TestAttempt.question_id == Question.question_id)
        .filter(TestAttempt.student_id == student_id, TestAttempt.paper_number == paper_number)
        .all()
    )
    if not rows and not db.query(ExamSubmission).filter_by(student_id=student_id, paper_number=paper_number).first():
        raise HTTPException(status_code=404, detail="No attempts found for this paper")

    questions = []
    correct_count = 0
    for attempt, question in rows:
        if attempt.is_correct:
            correct_count += 1
        questions.append(schemas.QuestionReviewOut(
            question_id=question.question_id,
            topic_id=question.topic_id,
            text=question.text,
            options=question.options,
            correct_answer=question.correct_answer,
            selected_option=attempt.selected_option,
            is_correct=attempt.is_correct,
        ))

    total = len(questions)
    return schemas.PaperReviewOut(
        paper_number=paper_number,
        total_questions=total,
        correct_count=correct_count,
        score_percent=round(100 * correct_count / total, 1) if total else 0.0,
        questions=questions,
    )


@app.get("/students/{student_id}/analytics", response_model=schemas.AnalyticsOut)
def get_analytics(student_id: str, db: Session = Depends(get_db)):
    """
    Thin wrapper around analytics.build_analytics — that module already
    computes real, database-derived stats from test_attempts; this just
    exposes it over HTTP. No new computation lives here.
    """
    return build_analytics(db, student_id)
