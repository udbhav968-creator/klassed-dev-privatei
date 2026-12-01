from pydantic import BaseModel, EmailStr, Field
from typing import Optional
from uuid import UUID


class AttemptIn(BaseModel):
    student_id: str
    question_id: str
    paper_number: int = Field(ge=1)
    selected_option: str
    time_taken_seconds: int = Field(ge=0, le=10_800)


class TopicStateOut(BaseModel):
    topic_id: str
    level: str
    pace_flag: Optional[str] = None
    avg_time_ratio: Optional[float] = None

    class Config:
        from_attributes = True


class QuestionOut(BaseModel):
    question_id: str
    topic_id: str
    difficulty: str
    text: str
    options: list[str]
    subject: Optional[str] = None

    class Config:
        from_attributes = True


# --- auth / onboarding ---

class SignupIn(BaseModel):
    name: str
    email: EmailStr
    password: str


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class OnboardingIn(BaseModel):
    class_level: str   # "11" | "12" | "dropper"
    target_neet_year: int


class InitialAssessmentAnswerIn(BaseModel):
    question_id: str
    selected_option: Optional[str] = None
    time_taken_seconds: int = Field(default=0, ge=0, le=10_800)
    time_spent_ms: int | None = Field(default=None, ge=0, le=10_800_000)
    was_visited: Optional[bool] = None
    visit_count: Optional[int] = Field(default=None, ge=0, le=500)
    answer_changes: Optional[int] = Field(default=None, ge=0, le=500)
    marked_for_review: Optional[bool] = None


class InitialAssessmentSubmitIn(BaseModel):
    answers: list[InitialAssessmentAnswerIn]


class FullPaperSubmitIn(InitialAssessmentSubmitIn):
    submission_id: UUID
    paper_number: int = Field(ge=1)
    answers: list[InitialAssessmentAnswerIn] = Field(min_length=1, max_length=180)


class InitialAssessmentOut(BaseModel):
    status: str
    total_questions: int
    answered_count: int
    correct_count: int
    score_percent: Optional[float] = None
    questions: list[QuestionOut] = []


class InitialAssessmentSummaryOut(BaseModel):
    total_questions: int
    answered_count: int
    correct_count: int
    score_percent: float


class StudentOut(BaseModel):
    student_id: str
    name: str
    email: str
    class_level: Optional[str] = None
    target_neet_year: Optional[int] = None
    onboarded: bool

    class Config:
        from_attributes = True


class StudentSessionOut(StudentOut):
    access_token: str


# --- paper review (post-submission only — never exposes answers mid-exam) ---

class QuestionReviewOut(BaseModel):
    question_id: str
    topic_id: str
    text: str
    options: list[str]
    correct_answer: str
    selected_option: str
    is_correct: bool


class PaperReviewOut(BaseModel):
    paper_number: int
    total_questions: int
    correct_count: int
    score_percent: float
    questions: list[QuestionReviewOut]


# --- analytics (read-only, derived entirely from real test_attempts rows) ---

class SubjectBreakdownOut(BaseModel):
    subject: str
    attempts: int
    correct: int
    accuracy: float


class RecentAttemptOut(BaseModel):
    question_id: str
    topic_id: str
    is_correct: bool
    time_taken_seconds: int
    timestamp: str


class AnalyticsOut(BaseModel):
    total_attempts: int
    correct_attempts: int
    accuracy: float
    topics_practiced: int
    subject_breakdown: list[SubjectBreakdownOut]
    recent_attempts: list[RecentAttemptOut]
    initial_assessment: Optional[InitialAssessmentSummaryOut] = None

