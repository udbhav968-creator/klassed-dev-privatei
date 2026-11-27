
"""
Adaptive paper generator.

- Preserves topic importance using proportional allocation.
- Allocates exactly total_length questions.
- Prefers the student's current difficulty.
- Falls back to other difficulty levels when necessary.
- Redistributes unavailable topic allocations.
- Never selects duplicate questions.
"""

import json
import random

from sqlalchemy.orm import Session
from fastapi import HTTPException

from .db_models import Question, StudentTopicState, Topic
from .paths import MODEL_DIR


with open(MODEL_DIR / "topic_importance.json") as f:
    _TOPIC_IMPORTANCE = json.load(f)


DIFFICULTY_ORDER = {
    "basic": ["basic", "medium", "advanced"],
    "medium": ["medium", "basic", "advanced"],
    "advanced": ["advanced", "medium", "basic"],
}


def allocate_questions(total_length: int, topic_weights: dict | None = None) -> dict:
    """
    Largest Remainder Method:
    Distributes exactly total_length questions proportionally
    according to topic importance.
    """

    if topic_weights is None:
        topic_weights = _TOPIC_IMPORTANCE
    total_weight = sum(topic_weights.values())

    if total_weight <= 0:
        raise ValueError("Topic importance weights must be positive.")

    exact_allocations = {
        topic: (weight / total_weight) * total_length
        for topic, weight in topic_weights.items()
    }

    allocations = {
        topic: int(value)
        for topic, value in exact_allocations.items()
    }

    remaining = total_length - sum(allocations.values())

    remainders = sorted(
        exact_allocations,
        key=lambda topic: exact_allocations[topic] - allocations[topic],
        reverse=True,
    )

    for topic in remainders[:remaining]:
        allocations[topic] += 1

    return allocations


NEET_SECTION_LENGTHS = {
    "Physics": 45,
    "Chemistry": 45,
    "Biology": 90,
}


def get_topic_subjects(db: Session) -> dict[str, str]:
    return {
        topic.topic_id: topic.subject.strip().title()
        for topic in db.query(Topic).all()
    }


def _section_question_pools(db: Session, subject_by_topic: dict[str, str]) -> dict[str, list[Question]]:
    questions_by_subject = {subject: [] for subject in NEET_SECTION_LENGTHS}
    for question in db.query(Question).all():
        subject = subject_by_topic.get(question.topic_id)
        if subject in questions_by_subject:
            questions_by_subject[subject].append(question)

    for subject, required in NEET_SECTION_LENGTHS.items():
        available = len(questions_by_subject[subject])
        if available < required:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Insufficient {subject} question bank. "
                    f"Required: {required}, Available: {available}."
                ),
            )
    return questions_by_subject


def generate_initial_assessment(db: Session) -> list[Question]:
    pools = _section_question_pools(db, get_topic_subjects(db))
    paper = []
    for subject, required in NEET_SECTION_LENGTHS.items():
        paper.extend(random.sample(pools[subject], required))
    return paper


def _generate_full_cbt(db: Session, student_id: str, subject_by_topic: dict[str, str]) -> list[Question]:
    pools = _section_question_pools(db, subject_by_topic)
    state_map = _get_student_topic_states(db, student_id)
    paper = []
    for subject, required in NEET_SECTION_LENGTHS.items():
        weights = {
            topic: weight
            for topic, weight in _TOPIC_IMPORTANCE.items()
            if subject_by_topic.get(topic) == subject
        }
        allocations = allocate_questions(required, weights) if weights else {}
        paper.extend(_select_questions(pools[subject], state_map, allocations, required))
    return paper


def generate_paper(
    db: Session,
    student_id: str,
    total_length: int = 180,
    *,
    subject_by_topic: dict[str, str] | None = None,
) -> list[Question]:
    if total_length == sum(NEET_SECTION_LENGTHS.values()):
        if subject_by_topic is None:
            subject_by_topic = get_topic_subjects(db)
        return _generate_full_cbt(db, student_id, subject_by_topic)

    all_questions = db.query(Question).all()

    if len(all_questions) < total_length:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Insufficient question bank. "
                f"Required: {total_length}, "
                f"Available: {len(all_questions)}."
            ),
        )

    return _select_questions(
        all_questions,
        _get_student_topic_states(db, student_id),
        allocate_questions(total_length),
        total_length,
    )


def _get_student_topic_states(db: Session, student_id: str) -> dict[str, StudentTopicState]:
    states = db.query(StudentTopicState).filter_by(student_id=student_id).all()
    return {
        state.topic_id: state
        for state in states
    }


def _select_questions(
    all_questions: list[Question],
    state_map: dict[str, StudentTopicState],
    allocations: dict,
    total_length: int,
) -> list[Question]:
    topic_pools = {}

    for question in all_questions:
        topic_pools.setdefault(
            question.topic_id, []
        ).append(question)

    paper = []
    selected_ids = set()

    # Select questions topic by topic.
    for topic_id, required in allocations.items():

        if required == 0:
            continue

        state = state_map.get(topic_id)

        level = state.level if state else "basic"

        difficulty_order = DIFFICULTY_ORDER.get(
            level, DIFFICULTY_ORDER["basic"]
        )

        pool = topic_pools.get(topic_id, [])

        selected_for_topic = []

        # Prefer the student's current difficulty.
        # Fall back to other difficulties if necessary.
        for difficulty in difficulty_order:

            remaining = required - len(selected_for_topic)

            if remaining <= 0:
                break

            candidates = [
                q for q in pool
                if q.difficulty == difficulty
                and q.question_id not in selected_ids
            ]

            take = min(remaining, len(candidates))

            chosen = random.sample(candidates, take)

            selected_for_topic.extend(chosen)

            for question in chosen:
                selected_ids.add(question.question_id)

        paper.extend(selected_for_topic)

    # Fill any remaining slots from the same question pool.
    shortage = total_length - len(paper)

    if shortage > 0:

        fallback_buckets = {
            0: [],
            1: [],
            2: [],
        }

        for question in all_questions:

            if question.question_id in selected_ids:
                continue

            state = state_map.get(question.topic_id)

            level = state.level if state else "basic"

            difficulty_order = DIFFICULTY_ORDER.get(
                level, DIFFICULTY_ORDER["basic"]
            )

            rank = (
                difficulty_order.index(question.difficulty)
                if question.difficulty in difficulty_order
                else 3
            )

            if rank < 3:
                fallback_buckets[rank].append(question)

        # Prefer current difficulty, then fallback difficulties.
        remaining_candidates = []

        for rank in [0, 1, 2]:
            random.shuffle(fallback_buckets[rank])
            remaining_candidates.extend(fallback_buckets[rank])

        selected_extra = remaining_candidates[:shortage]

        paper.extend(selected_extra)

        for question in selected_extra:
            selected_ids.add(question.question_id)

    if len(paper) != total_length:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Could not generate a complete paper. "
                f"Generated {len(paper)} of {total_length} questions."
            ),
        )

    # Shuffle final paper.
    random.shuffle(paper)

    return paper
