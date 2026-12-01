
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
import zlib

from sqlalchemy.orm import Session
from fastapi import HTTPException

from .db_models import Question, StudentTopicState, TestAttempt, Topic
from .paths import MODEL_DIR, PROJECT_ROOT

ASSESSMENT_FORMS_PATH = PROJECT_ROOT / "ml" / "model" / "assessment_forms.json"
_TIER_FILL_ORDER = ("medium", "basic", "advanced")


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


def _load_assessment_forms() -> list[list[str]]:
    try:
        data = json.loads(ASSESSMENT_FORMS_PATH.read_text(encoding="utf-8"))
        return [form["question_ids"] for form in data["forms"] if form.get("question_ids")]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def generate_initial_assessment(db: Session, student_id: str | None = None) -> list[Question]:
    """
    Serve one of the ML package's equated 180-question forms (ml/model/assessment_forms.json),
    so every student's baseline is on the same difficulty scale and AIR estimates are comparable.
    The form is picked deterministically from the student ID. Form items missing from the
    database are replaced by unused questions of the same subject (medium first). Falls back
    to a random NEET-pattern sample only if the forms file is unavailable.
    """
    subject_by_topic = get_topic_subjects(db)
    pools = _section_question_pools(db, subject_by_topic)
    forms = _load_assessment_forms()
    if not forms:
        paper = []
        for subject, required in NEET_SECTION_LENGTHS.items():
            paper.extend(random.sample(pools[subject], required))
        return paper

    key = student_id or "anonymous"
    form = forms[zlib.crc32(key.encode("utf-8")) % len(forms)]
    rng = random.Random(f"initial-assessment:{key}")
    by_id = {q.question_id: q for qs in pools.values() for q in qs}
    paper = []
    for subject, required in NEET_SECTION_LENGTHS.items():
        chosen = [by_id[qid] for qid in form if qid in by_id and subject_by_topic.get(by_id[qid].topic_id) == subject][:required]
        taken = {q.question_id for q in chosen}
        if len(chosen) < required:
            spare = [q for q in pools[subject] if q.question_id not in taken]
            rng.shuffle(spare)
            spare.sort(key=lambda q: _TIER_FILL_ORDER.index(q.difficulty) if q.difficulty in _TIER_FILL_ORDER else len(_TIER_FILL_ORDER))
            chosen.extend(spare[: required - len(chosen)])
        paper.extend(chosen)
    return paper


def _canonical_chapter(topic_id: str) -> str:
    for suffix in (" (Physics)", " (Chemistry)", " (Biology)"):
        if topic_id.endswith(suffix):
            return topic_id[: -len(suffix)]
    return topic_id


def _generate_full_cbt(db: Session, student_id: str, subject_by_topic: dict[str, str]) -> list[Question]:
    pools = _section_question_pools(db, subject_by_topic)
    state_map = _get_student_topic_states(db, student_id)
    seen_ids = _get_seen_question_ids(db, student_id)
    split_counts: dict[str, int] = {}
    for tid in subject_by_topic:
        base = _canonical_chapter(tid)
        split_counts[base] = split_counts.get(base, 0) + 1

    paper = []
    for subject, required in NEET_SECTION_LENGTHS.items():
        weights = {}
        for tid, subj in subject_by_topic.items():
            if subj != subject:
                continue
            if tid in _TOPIC_IMPORTANCE:
                weights[tid] = _TOPIC_IMPORTANCE[tid]
            else:
                base = _canonical_chapter(tid)
                if base in _TOPIC_IMPORTANCE:
                    weights[tid] = _TOPIC_IMPORTANCE[base] / max(1, split_counts.get(base, 1))
        allocations = allocate_questions(required, weights) if weights else {}
        paper.extend(_select_questions(pools[subject], state_map, allocations, required, seen_ids=seen_ids))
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
        seen_ids=_get_seen_question_ids(db, student_id),
    )


def _get_student_topic_states(db: Session, student_id: str) -> dict[str, StudentTopicState]:
    states = db.query(StudentTopicState).filter_by(student_id=student_id).all()
    return {
        state.topic_id: state
        for state in states
    }


def _get_seen_question_ids(db: Session, student_id: str) -> set[str]:
    rows = db.query(TestAttempt.question_id).filter_by(student_id=student_id).distinct().all()
    return {row[0] for row in rows}


def _select_questions(
    all_questions: list[Question],
    state_map: dict[str, StudentTopicState],
    allocations: dict,
    total_length: int,
    *,
    seen_ids: set[str] | None = None,
) -> list[Question]:
    seen_ids = seen_ids or set()
    topic_pools = {}

    for question in all_questions:
        topic_pools.setdefault(
            question.topic_id, []
        ).append(question)

    paper = []
    selected_ids = set()

    # Select questions topic by topic: prefer unseen questions at the student's
    # target difficulty, falling back to adjacent unseen difficulties before
    # ever repeating previously attempted items.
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

        for allow_seen in (False, True):
            for difficulty in difficulty_order:

                remaining = required - len(selected_for_topic)

                if remaining <= 0:
                    break

                candidates = [
                    q for q in pool
                    if q.difficulty == difficulty
                    and q.question_id not in selected_ids
                    and (allow_seen or q.question_id not in seen_ids)
                ]

                take = min(remaining, len(candidates))

                chosen = random.sample(candidates, take)

                selected_for_topic.extend(chosen)

                for question in chosen:
                    selected_ids.add(question.question_id)

        paper.extend(selected_for_topic)

    # Fill any remaining slots from the same question pool (unseen first).
    shortage = total_length - len(paper)

    if shortage > 0:

        fallback_buckets = {
            (allow_seen, rank): []
            for allow_seen in (False, True)
            for rank in (0, 1, 2)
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
                fallback_buckets[(question.question_id in seen_ids, rank)].append(question)

        # Prefer unseen questions at current difficulty, then unseen fallbacks, then seen.
        remaining_candidates = []

        for allow_seen in (False, True):
            for rank in (0, 1, 2):
                bucket = fallback_buckets[(allow_seen, rank)]
                random.shuffle(bucket)
                remaining_candidates.extend(bucket)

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
