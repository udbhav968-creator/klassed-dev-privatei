import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import klassedLogo from "../../../klassed-logo.png";
import { api, ApiError } from "../../lib/api";
import {
  OPTION_LETTERS,
  type InitialAssessment,
  type PaperReviewOut,
  type QuestionOut,
} from "../../types";
import { Card } from "../../components/ui/Card";
import { Button } from "../../components/ui/Button";
import { getQuestionRemediation, loadPaper } from "../../lib/mlApi";
import type { PaperSource, SocraticRemediation } from "../../types/ml";
import { AirEstimatePanel } from "../ml/AirEstimatePanel";
import { ExamTelemetryPanel } from "../ml/ExamTelemetryPanel";
import { EXAM_DURATION_MS, EXAM_DURATION_SECONDS, readExamDraft, saveExamDraft } from "./examSession";

interface ExamScreenProps {
  studentId: string;
  paperNumber: number;
  onExit: () => void;
  onStartNext: () => void;
  onPracticeTopic?: (topicId: string) => void;
  initialAssessment?: boolean;
  source?: PaperSource;
}

type LoadState = "loading" | "ready" | "error" | "empty" | "submitting" | "submit-error" | "results";
type QuestionStatus = "not-visited" | "not-answered" | "answered" | "marked" | "answered-marked";
type SectionReport = { subject: string; total: number; counts: Record<QuestionStatus, number> };

const NEET_SUBJECTS = ["Physics", "Chemistry", "Biology"];
const QUESTION_STATUSES = {
  answered: { label: "Answered", shape: "bg-[#337548] text-white [clip-path:polygon(25%_0,75%_0,100%_34%,100%_100%,0_100%,0_34%)]" },
  "not-answered": { label: "Not answered", shape: "bg-[#ad3e2b] text-white [clip-path:polygon(0_0,100%_0,100%_66%,75%_100%,25%_100%,0_66%)]" },
  "not-visited": { label: "Not visited", shape: "rounded-md border border-slate-300 bg-slate-100 text-slate-700" },
  marked: { label: "Marked for review", shape: "rounded-full bg-[#7044a0] text-white" },
  "answered-marked": { label: "Answered and marked for review", shape: "rounded-full bg-[#7044a0] text-white" },
} satisfies Record<QuestionStatus, { label: string; shape: string }>;

const LEGEND_STATUSES = Object.keys(QUESTION_STATUSES) as QuestionStatus[];
const subjectChipClass = "rounded-md border px-2.5 py-1.5 text-xs font-bold capitalize text-brand-navy";
const activeSubjectChipClass = "border-[#b9d7e8] bg-[#e8f3fa]";

function StatusTile({ status, value, compact = false }: { status: QuestionStatus; value: number; compact?: boolean }) {
  return (
    <span
      aria-hidden="true"
      className={`relative grid shrink-0 place-items-center font-semibold tabular-nums ${compact ? "h-7 w-7 text-xs" : "h-10 w-full max-w-10 text-sm"} ${QUESTION_STATUSES[status].shape}`}
    >
      {value}
      {status === "answered-marked" && (
        <span className="absolute -bottom-0.5 -right-0.5 grid h-3.5 w-3.5 place-items-center rounded-full border border-white bg-[#337548] text-[9px] leading-none text-white">
          ✓
        </span>
      )}
    </span>
  );
}

const formatTime = (seconds: number) => {
  const safe = Math.max(0, seconds);
  const hours = Math.floor(safe / 3600).toString().padStart(2, "0");
  const minutes = Math.floor((safe % 3600) / 60).toString().padStart(2, "0");
  const secs = (safe % 60).toString().padStart(2, "0");
  return `${hours}:${minutes}:${secs}`;
};

function createSubmissionId() {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join("-");
}

export function ExamScreen({
  studentId,
  paperNumber,
  onExit,
  onStartNext,
  onPracticeTopic,
  initialAssessment = false,
  source,
}: ExamScreenProps) {
  const [questions, setQuestions] = useState<QuestionOut[]>([]);
  const [loadState, setLoadState] = useState<LoadState>("loading");
  const [errorMessage, setErrorMessage] = useState("");
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [answers, setAnswers] = useState<Record<number, number>>({});
  const [visited, setVisited] = useState<Set<number>>(() => new Set());
  const [marked, setMarked] = useState<Set<number>>(() => new Set());
  const [review, setReview] = useState<PaperReviewOut | null>(null);
  const [initialResult, setInitialResult] = useState<InitialAssessment | null>(null);
  const [confirmingSubmit, setConfirmingSubmit] = useState(false);
  const [remainingSeconds, setRemainingSeconds] = useState(EXAM_DURATION_SECONDS);
  const [isFullscreen, setIsFullscreen] = useState(Boolean(document.fullscreenElement));
  const [paletteOpen, setPaletteOpen] = useState(false);
  const sourceKey = source ? (source.kind === "topic" ? `topic:${source.topicId}` : source.kind) : "full";
  const deadlineAt = useRef(0);
  const submissionId = useRef("");
  const submissionRequested = useRef(false);
  const requestInFlight = useRef(false);
  const submissionComplete = useRef(false);
  const timeByQuestion = useRef<Record<number, number>>({});
  const visitsByQuestion = useRef<Record<number, number>>({});
  const answerChangesByQuestion = useRef<Record<number, number>>({});
  const activeVisit = useRef<{ index: number; startedAt: number } | null>(null);

  useEffect(() => {
    const draft = readExamDraft(studentId, initialAssessment);
    const draftKey = draft?.source
      ? (draft.source.kind === "topic" ? `topic:${draft.source.topicId}` : draft.source.kind)
      : "full";
    if (draft?.questions.length && (initialAssessment || draftKey === sourceKey)) {
      submissionId.current = draft.submissionId;
      deadlineAt.current = draft.deadlineAt;
      submissionRequested.current = draft.submissionRequested;
      timeByQuestion.current = draft.timeByQuestion;
      visitsByQuestion.current = draft.visitsByQuestion ?? {};
      answerChangesByQuestion.current = draft.answerChangesByQuestion ?? {};
      setRemainingSeconds(Math.max(0, Math.ceil((draft.deadlineAt - Date.now()) / 1000)));
      setQuestions(draft.questions);
      setSelectedIndex(draft.selectedIndex);
      setAnswers(draft.answers);
      setVisited(new Set(draft.visited));
      setMarked(new Set(draft.marked));
      setLoadState("ready");
      return;
    }

    let cancelled = false;
    (initialAssessment ? api.getInitialAssessment(studentId) : loadPaper(studentId, source))
      .then((data) => {
        if (cancelled) return;
        const nextQuestions = Array.isArray(data) ? data : data.questions;
        if (!Array.isArray(data) && data.status === "not_required") {
          onExit();
          return;
        }
        if (!Array.isArray(data) && data.status === "completed") {
          onExit();
          return;
        }
        submissionId.current = initialAssessment ? "" : createSubmissionId();
        deadlineAt.current = Date.now() + EXAM_DURATION_MS;
        setQuestions(nextQuestions);
        setLoadState(nextQuestions.length === 0 ? "empty" : "ready");
      })
      .catch((err) => {
        if (cancelled) return;
        setErrorMessage(err instanceof ApiError ? err.message : "Something went wrong while loading the paper.");
        setLoadState("error");
      });
    return () => { cancelled = true; };
  }, [initialAssessment, studentId, sourceKey]);

  useEffect(() => {
    const syncFullscreen = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", syncFullscreen);
    return () => document.removeEventListener("fullscreenchange", syncFullscreen);
  }, []);

  const sections = useMemo(() => {
    const bySubject = new Map<string, number[]>([...NEET_SUBJECTS, "Other"].map((subject) => [subject, []]));
    questions.forEach((question, questionIndex) => {
      const name = question.subject?.trim().toLowerCase();
      const subject = NEET_SUBJECTS.find((item) => item.toLowerCase() === name) ?? "Other";
      bySubject.get(subject)?.push(questionIndex);
    });
    return [...bySubject]
      .filter(([, questionIndexes]) => questionIndexes.length > 0)
      .map(([subject, questionIndexes]) => ({
        subject: subject === "Other" && questionIndexes.length === questions.length
          ? "All questions"
          : subject,
        questionIndexes,
      }));
  }, [questions]);

  const index = selectedIndex ?? sections[0]?.questionIndexes[0] ?? 0;
  const current = questions[index];
  const activeSection = sections.find(({ questionIndexes }) => questionIndexes.includes(index)) ?? sections[0];
  const sectionIndexes = activeSection?.questionIndexes ?? [];
  const sectionPosition = sectionIndexes.indexOf(index);
  const previousIndex = sectionIndexes[sectionPosition - 1];
  const nextIndex = sectionIndexes[sectionPosition + 1];

  const finishVisit = useCallback(() => {
    const visit = activeVisit.current;
    if (!visit) return;
    const elapsed = Math.max(0, Math.min(Date.now(), deadlineAt.current) - visit.startedAt);
    timeByQuestion.current[visit.index] = (timeByQuestion.current[visit.index] ?? 0) + elapsed;
    activeVisit.current = null;
  }, []);

  const persistDraft = useCallback(() => {
    if (submissionComplete.current) return;
    saveExamDraft(studentId, initialAssessment, {
      submissionId: submissionId.current,
      paperNumber,
      source,
      deadlineAt: deadlineAt.current,
      questions,
      selectedIndex,
      answers,
      visited: [...visited],
      marked: [...marked],
      timeByQuestion: timeByQuestion.current,
      visitsByQuestion: visitsByQuestion.current,
      answerChangesByQuestion: answerChangesByQuestion.current,
      submissionRequested: submissionRequested.current,
    });
  }, [studentId, initialAssessment, paperNumber, source, questions, selectedIndex, answers, visited, marked]);

  useEffect(() => {
    if (loadState !== "ready" && loadState !== "submitting" && loadState !== "submit-error") return;
    persistDraft();
    function checkpoint() {
      finishVisit();
      persistDraft();
    }
    function checkpointWhenHidden() {
      if (document.hidden) checkpoint();
    }
    window.addEventListener("pagehide", checkpoint);
    document.addEventListener("visibilitychange", checkpointWhenHidden);
    return () => {
      window.removeEventListener("pagehide", checkpoint);
      document.removeEventListener("visibilitychange", checkpointWhenHidden);
    };
  }, [loadState, finishVisit, persistDraft]);

  useEffect(() => {
    if (loadState !== "ready" || !questions[index] || confirmingSubmit || submissionRequested.current) return;
    setVisited((prev) => prev.has(index) ? prev : new Set(prev).add(index));
    visitsByQuestion.current[index] = (visitsByQuestion.current[index] ?? 0) + 1;

    function trackVisibleQuestion() {
      const now = Date.now();
      if (document.hidden) finishVisit();
      else if (!activeVisit.current && now < deadlineAt.current && !submissionRequested.current) {
        activeVisit.current = { index, startedAt: now };
      }
    }

    trackVisibleQuestion();
    document.addEventListener("visibilitychange", trackVisibleQuestion);
    window.addEventListener("pageshow", trackVisibleQuestion);
    return () => {
      finishVisit();
      document.removeEventListener("visibilitychange", trackVisibleQuestion);
      window.removeEventListener("pageshow", trackVisibleQuestion);
    };
  }, [index, loadState, questions, confirmingSubmit, finishVisit]);

  const questionStatuses = useMemo(
    () => questions.map((_, questionIndex): QuestionStatus => {
      const hasAnswer = questionIndex in answers;
      if (marked.has(questionIndex)) return hasAnswer ? "answered-marked" : "marked";
      if (hasAnswer) return "answered";
      return visited.has(questionIndex) ? "not-answered" : "not-visited";
    }),
    [answers, marked, questions, visited],
  );

  const sectionReports = useMemo(() => sections.map(({ subject, questionIndexes }): SectionReport => {
    const counts = { answered: 0, "not-answered": 0, "not-visited": 0, marked: 0, "answered-marked": 0 };
    questionIndexes.forEach((questionIndex) => { counts[questionStatuses[questionIndex]] += 1; });
    return { subject, total: questionIndexes.length, counts };
  }), [questionStatuses, sections]);
  const activeReport = sectionReports.find(({ subject }) => subject === activeSection?.subject);

  function canEdit() {
    return !submissionRequested.current && Date.now() < deadlineAt.current;
  }

  function goTo(questionIndex: number | undefined) {
    if (!canEdit() || questionIndex === undefined || !questions[questionIndex]) return;
    if (questionIndex !== index) finishVisit();
    setSelectedIndex(questionIndex);
    setPaletteOpen(false);
  }

  function selectOption(optionIndex: number) {
    if (!canEdit()) return;
    setAnswers((prev) => {
      if (index in prev && prev[index] !== optionIndex) {
        answerChangesByQuestion.current[index] = (answerChangesByQuestion.current[index] ?? 0) + 1;
      }
      return { ...prev, [index]: optionIndex };
    });
  }

  function clearResponse() {
    if (!canEdit()) return;
    setAnswers((prev) => {
      if (!(index in prev)) return prev;
      answerChangesByQuestion.current[index] = (answerChangesByQuestion.current[index] ?? 0) + 1;
      const next = { ...prev };
      delete next[index];
      return next;
    });
  }

  function toggleMarkForReview() {
    if (!canEdit()) return;
    setMarked((prev) => {
      const next = new Set(prev);
      if (next.has(index)) next.delete(index);
      else next.add(index);
      return next;
    });
    goTo(nextIndex);
  }

  async function toggleFullscreen() {
    try {
      if (!document.fullscreenElement) await document.documentElement.requestFullscreen();
      else await document.exitFullscreen();
    } catch {
      setErrorMessage("Fullscreen mode was blocked by your browser. You can continue in the current window.");
    }
  }

  const handleSubmitPaper = useCallback(async () => {
    if (requestInFlight.current || submissionComplete.current) return;
    requestInFlight.current = true;
    submissionRequested.current = true;
    finishVisit();
    persistDraft();
    setConfirmingSubmit(false);
    setLoadState("submitting");
    setErrorMessage("");
    try {
      const responses = questions.map((question, questionIndex) => {
        const optionIndex = answers[questionIndex];
        const milliseconds = Math.min(EXAM_DURATION_MS, timeByQuestion.current[questionIndex] ?? 0);
        const wasVisited = visited.has(questionIndex);
        return {
          question_id: question.question_id,
          selected_option: optionIndex === undefined ? null : OPTION_LETTERS[optionIndex],
          time_taken_seconds: Math.round(milliseconds / 1000),
          time_spent_ms: milliseconds,
          was_visited: wasVisited,
          visit_count: visitsByQuestion.current[questionIndex] ?? (wasVisited ? 1 : 0),
          answer_changes: answerChangesByQuestion.current[questionIndex] ?? 0,
          marked_for_review: marked.has(questionIndex),
        };
      });
      if (initialAssessment) {
        const result = await api.submitInitialAssessment(studentId, responses);
        submissionComplete.current = true;
        setInitialResult(result);
        saveExamDraft(studentId, initialAssessment, null);
        if (document.fullscreenElement) await document.exitFullscreen().catch(() => undefined);
        onExit();
        return;
      }

      const reviewData = await api.submitFullPaper(studentId, paperNumber, submissionId.current, responses);
      submissionComplete.current = true;
      saveExamDraft(studentId, initialAssessment, null);
      setReview(reviewData);
      setLoadState("results");
      if (document.fullscreenElement) await document.exitFullscreen().catch(() => undefined);
    } catch (err) {
      setErrorMessage(err instanceof ApiError ? err.message : "Couldn't submit your paper. Please try again.");
      setLoadState("submit-error");
    } finally {
      requestInFlight.current = false;
    }
  }, [answers, finishVisit, initialAssessment, marked, onExit, paperNumber, persistDraft, questions, studentId, visited]);

  useEffect(() => {
    if (loadState !== "ready") return;
    function updateCountdown() {
      const seconds = Math.max(0, Math.ceil((deadlineAt.current - Date.now()) / 1000));
      setRemainingSeconds(seconds);
      if (seconds === 0 || submissionRequested.current) void handleSubmitPaper();
    }
    updateCountdown();
    const timer = window.setInterval(updateCountdown, 250);
    document.addEventListener("visibilitychange", updateCountdown);
    window.addEventListener("pageshow", updateCountdown);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", updateCountdown);
      window.removeEventListener("pageshow", updateCountdown);
    };
  }, [loadState, handleSubmitPaper]);

  useEffect(() => {
    if (loadState !== "submit-error") return;
    const retryWhenOnline = () => { void handleSubmitPaper(); };
    window.addEventListener("online", retryWhenOnline);
    return () => window.removeEventListener("online", retryWhenOnline);
  }, [loadState, handleSubmitPaper]);

  if (loadState === "loading") {
    return <div className="fixed inset-0 z-[100] grid place-items-center bg-[#f4f6f8] p-5"><Card className="w-full max-w-lg p-10 text-center"><div className="mx-auto mb-4 h-10 w-10 animate-spin rounded-full border-4 border-[#dce5eb] border-t-[#1472a5]"/><h2 className="text-lg font-semibold text-[#102f46]">Preparing your practice paper</h2><p className="mt-2 text-sm text-slate-500">Please wait while we load your questions.</p></Card></div>;
  }

  if (loadState === "error" || loadState === "empty") {
    return <div className="fixed inset-0 z-[100] grid place-items-center bg-[#f4f6f8] p-5"><Card className="w-full max-w-lg p-8 text-center"><div className="mx-auto mb-4 grid h-12 w-12 place-items-center rounded-full bg-red-50 text-xl text-red-600">!</div><h2 className="text-xl font-bold text-[#102f46]">{loadState === "empty" ? "No questions available" : "Couldn't load your paper"}</h2><p className="mt-2 text-sm leading-6 text-slate-500">{loadState === "empty" ? "There are currently no questions available for this practice paper. Please try again later." : errorMessage}</p><div className="mt-6 flex justify-center gap-3"><Button variant="secondary" onClick={onExit}>Back to dashboard</Button><Button onClick={() => window.location.reload()}>Try again</Button></div></Card></div>;
  }

  if (loadState === "submit-error") {
    return (
      <div className="fixed inset-0 z-[120] grid place-items-center bg-slate-950/55 p-4">
        <Card className="w-full max-w-lg p-7 text-center shadow-2xl">
          <div className="mx-auto mb-4 grid h-12 w-12 place-items-center rounded-full bg-red-50 text-xl text-red-600">
            !
          </div>
          <h2 className="text-xl font-bold text-[#102f46]">Could not submit assessment</h2>
          <p role="alert" className="mt-2 text-sm leading-6 text-slate-600">
            {errorMessage || "Please try again. Your answers are still on this screen."}
          </p>
          <div className="mt-6 flex justify-center gap-3">
            <Button onClick={handleSubmitPaper}>Try submission again</Button>
          </div>
        </Card>
      </div>
    );
  }

  if (loadState === "results" && initialResult) {
    return (
      <div className="fixed inset-0 z-[100] overflow-y-auto bg-[#f4f6f8] p-4 sm:p-8">
        <InitialAssessmentResults result={initialResult} onContinue={onExit} />
      </div>
    );
  }

  if (loadState === "results" && review) {
    return (
      <div className="fixed inset-0 z-[100] overflow-y-auto bg-[#f4f6f8] p-4 sm:p-8">
        <ResultsView
          studentId={studentId}
          review={review}
          totalInPaper={questions.length}
          onExit={onExit}
          onStartNext={onStartNext}
          onPracticeTopic={onPracticeTopic}
        />
      </div>
    );
  }

  const currentStatus = questionStatuses[index] ?? "not-visited";
  const questionNumber = sectionPosition + 1;
  const canGoNext = nextIndex !== undefined;
  const submitting = loadState === "submitting";
  const actionClass = "!min-h-10 !rounded-md !px-3 !py-2 !text-xs sm:!px-4";
  const primaryActionClass = `${actionClass} !bg-brand-blue hover:!bg-brand-blue-dark`;

  return (
    <div className="fixed inset-0 z-[100] flex flex-col overflow-hidden bg-white text-slate-800">
      <header className="flex shrink-0 items-center justify-between gap-2.5 border-b-2 border-brand-blue bg-brand-navy px-3 py-2.5 text-white sm:gap-4 sm:px-5">
        <div className="flex min-w-0 items-center gap-2.5 sm:gap-4">
          <div className="flex h-8 shrink-0 items-center rounded-md bg-white px-2 sm:h-9 sm:px-3">
            <img src={klassedLogo} alt="Klassed" className="h-auto w-[68px] sm:w-[104px]" />
          </div>
          <div className="min-w-0">
            <h1 className="text-sm font-bold sm:text-base">
              {initialAssessment
                ? "Initial NEET Assessment"
                : source?.kind === "adaptive"
                  ? "Adaptive Practice Test"
                  : source?.kind === "topic"
                    ? `Topic Test · ${source.topicId}`
                    : "NEET Full CBT Test"}
            </h1>
            <p className="text-xs text-slate-300">
              {initialAssessment ? `Baseline assessment · ${questions.length} questions` : `Paper ${paperNumber} · ${questions.length} questions`}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={toggleFullscreen}
          className="shrink-0 rounded-md border border-white/40 px-3 py-1.5 text-xs font-semibold hover:bg-white/10 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2"
        >
          {isFullscreen ? "Exit full screen" : "Full screen"}
        </button>
      </header>

      <div className="relative grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)] lg:grid-cols-[minmax(0,1fr)_20rem] xl:grid-cols-[minmax(0,1fr)_22rem]">
        <main className="flex min-h-0 min-w-0 flex-col">
          <div className="flex shrink-0 flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b border-slate-300 bg-slate-100 px-3 py-2 sm:px-5">
            <nav aria-label="Exam subjects" className="flex flex-wrap gap-1.5">
              {sections.map((section) => {
                const isActive = section === activeSection;
                return (
                  <button
                    key={section.subject}
                    type="button"
                    onClick={() => {
                      if (!isActive) goTo(section.questionIndexes[0]);
                    }}
                    aria-current={isActive ? "true" : undefined}
                    className={`${subjectChipClass} focus-visible:outline focus-visible:outline-2 focus-visible:outline-brand-blue ${isActive ? activeSubjectChipClass : "border-slate-300 bg-white hover:bg-slate-50"}`}
                  >
                    {section.subject} <span className="ml-1 font-medium text-slate-600">{section.questionIndexes.length}</span>
                  </button>
                );
              })}
            </nav>
            <div className="ml-auto flex items-center gap-2.5">
              <div className="flex flex-wrap items-baseline gap-x-1.5 text-xs text-slate-600">
                Time remaining
                <span role="timer" className={`font-mono text-sm font-bold tabular-nums ${remainingSeconds <= 300 ? "text-red-700" : "text-brand-navy"}`}>{formatTime(remainingSeconds)}</span>
              </div>
              <button
                type="button"
                aria-controls="exam-question-palette"
                aria-expanded={paletteOpen}
                onClick={() => setPaletteOpen((open) => !open)}
                className="rounded-md border border-slate-300 bg-white px-2 py-1.5 text-xs font-semibold text-brand-blue hover:bg-slate-50 lg:hidden"
              >
                Question palette
              </button>
            </div>
          </div>

          <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1.5 border-b border-slate-200 px-3 py-2.5 text-xs sm:px-5">
            <h2 className="font-bold text-brand-navy">Question {questionNumber} <span className="font-normal text-slate-500">of {sectionIndexes.length}</span></h2>
            <span className="border-l border-slate-200 pl-4 text-slate-600">Single correct answer</span>
            <span className="font-semibold text-slate-600 sm:ml-auto">{QUESTION_STATUSES[currentStatus].label}</span>
          </div>

          <section key={index} aria-label={`Question ${questionNumber} content`} className="min-h-0 flex-1 overflow-y-auto px-4 py-4 sm:px-6 sm:py-5">
            <p className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-500">
              <span>Topic {current?.topic_id ?? "—"}</span>
              <span>Question ID {current?.question_id}</span>
            </p>
            <p className="mt-4 max-w-4xl whitespace-pre-wrap text-sm leading-7 text-slate-900 sm:text-base">{current?.text}</p>
            <div className="mt-5 grid max-w-4xl gap-1.5" role="group" aria-label="Answer choices">
              {current?.options.map((optionText, optionIndex) => {
                const selected = answers[index] === optionIndex;
                return (
                  <button
                    key={optionIndex}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => selectOption(optionIndex)}
                    className={`flex min-h-11 w-full items-start gap-3 rounded-md border px-3 py-2.5 text-left text-sm leading-6 focus-visible:outline focus-visible:outline-2 focus-visible:outline-brand-blue ${selected ? "border-[#b9d7e8] bg-[#edf6fb] text-brand-navy" : "border-transparent hover:bg-slate-50"}`}
                  >
                    <span aria-hidden="true" className={`mt-1 grid h-4 w-4 shrink-0 place-items-center rounded-full border ${selected ? "border-brand-blue" : "border-slate-400"}`}>
                      {selected && <span className="h-2 w-2 rounded-full bg-brand-blue" />}
                    </span>
                    <span className="shrink-0 font-semibold">{OPTION_LETTERS[optionIndex].toUpperCase()}.</span>
                    <span className="min-w-0 whitespace-pre-wrap break-words">{optionText}</span>
                  </button>
                );
              })}
            </div>
          </section>

          {submitting && <p role="status" className="shrink-0 border-t border-slate-200 px-4 py-2 text-xs font-semibold text-brand-blue">Submitting your responses…</p>}
          <footer className="flex min-h-16 shrink-0 flex-wrap items-center justify-between gap-2 border-t border-slate-300 bg-slate-50 px-3 py-2 sm:px-5" aria-label="Question actions">
            <div className="flex flex-wrap gap-2">
              <Button type="button" variant="secondary" onClick={toggleMarkForReview} className={actionClass}>
                {marked.has(index)
                  ? canGoNext ? "Unmark & Next" : "Unmark review"
                  : canGoNext ? "Mark for Review & Next" : "Mark for Review"}
              </Button>
              <Button type="button" variant="secondary" onClick={clearResponse} disabled={!(index in answers)} className={actionClass}>
                Clear Response
              </Button>
            </div>
            <div className="flex flex-wrap gap-2">
              <Button type="button" variant="secondary" onClick={() => goTo(previousIndex)} disabled={previousIndex === undefined} className={actionClass}>
                Previous
              </Button>
              <Button type="button" onClick={() => goTo(nextIndex)} disabled={!canGoNext || submitting} className={primaryActionClass}>
                Save &amp; Next
              </Button>
              <Button type="button" onClick={() => setConfirmingSubmit(true)} disabled={submitting} className={`${actionClass} lg:hidden`}>
                Submit Test
              </Button>
            </div>
          </footer>
        </main>

        <aside
          id="exam-question-palette"
          aria-labelledby="exam-palette-title"
          className={`${paletteOpen ? "flex" : "hidden"} absolute inset-y-0 right-0 z-10 w-[min(100%,22rem)] min-h-0 flex-col border-l border-slate-300 bg-[#f1f6fa] shadow-xl lg:static lg:flex lg:w-auto lg:shadow-none`}
        >
          <div className="flex shrink-0 items-center justify-between gap-3 border-b border-[#d4e0e9] bg-[#e5eff6] px-4 py-2.5">
            <h2 id="exam-palette-title" className="text-sm font-bold text-brand-navy">Question Palette</h2>
            <button type="button" onClick={() => setPaletteOpen(false)} className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-semibold text-brand-blue lg:hidden">
              Close
            </button>
          </div>

          <ul aria-label="Question statuses" className="grid shrink-0 grid-cols-2 gap-x-2 gap-y-2.5 bg-white px-4 py-3 text-xs leading-4 text-slate-700">
            {LEGEND_STATUSES.map((status) => (
              <li key={status} className={`flex items-center gap-2 ${status === "answered-marked" ? "col-span-2" : ""}`}>
                <StatusTile status={status} value={activeReport?.counts[status] ?? 0} compact />
                <span className="sr-only">{activeReport?.counts[status] ?? 0} </span>
                <span>{QUESTION_STATUSES[status].label}</span>
              </li>
            ))}
          </ul>
          <div className="shrink-0 border-y border-[#d4e0e9] bg-[#e5eff6] px-4 py-2 text-xs font-semibold text-brand-navy">
            {activeSection?.subject === "All questions" ? "Choose a question" : `${activeSection?.subject} questions`}
          </div>
          <div key={activeSection?.subject} role="group" aria-label="Question numbers" className="min-h-0 flex-1 overflow-y-auto">
            <div className="grid grid-cols-5 gap-x-2.5 gap-y-2 px-4 py-3">
              {sectionIndexes.map((questionIndex, position) => {
                const status = questionStatuses[questionIndex];
                return (
                  <button
                    key={questionIndex}
                    type="button"
                    aria-label={`Question ${position + 1}, ${QUESTION_STATUSES[status].label}`}
                    aria-current={questionIndex === index ? "step" : undefined}
                    onClick={() => goTo(questionIndex)}
                    className={`grid min-w-0 place-items-center rounded-md p-0.5 transition-colors hover:bg-[#dce9f2] focus-visible:outline focus-visible:outline-2 focus-visible:outline-brand-blue ${questionIndex === index ? "outline outline-2 outline-brand-blue" : ""}`}
                  >
                    <StatusTile status={status} value={position + 1} />
                  </button>
                );
              })}
            </div>
          </div>
          <footer className="flex min-h-16 shrink-0 items-center border-t border-slate-300 bg-[#e5eff6] px-4 py-2">
            <Button type="button" onClick={() => setConfirmingSubmit(true)} disabled={submitting} className={`${primaryActionClass} w-full`}>
              {submitting ? "Submitting…" : "Submit Test"}
            </Button>
          </footer>
        </aside>
      </div>

      {confirmingSubmit && <ConfirmSubmitDialog sections={sectionReports} onCancel={() => setConfirmingSubmit(false)} onConfirm={handleSubmitPaper} />}
    </div>
  );
}

function ConfirmSubmitDialog({ sections, onCancel, onConfirm }: {
  sections: SectionReport[];
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = dialogRef.current;
    if (dialog && !dialog.open) {
      dialog.showModal();
      dialog.querySelector("h2")?.focus({ preventScroll: true });
      dialog.scrollTop = 0;
    }
  }, []);

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="submit-title"
      aria-describedby="submit-description"
      onCancel={(event) => {
        event.preventDefault();
        onCancel();
      }}
      className="max-h-[calc(100dvh-2rem)] w-[calc(100%-2rem)] max-w-4xl overflow-y-auto rounded-xl border border-slate-200 bg-white p-4 shadow-xl backdrop:bg-slate-950/55 sm:p-6"
    >
      <h2 id="submit-title" tabIndex={-1} className="text-xl font-bold text-brand-navy">Submit your test?</h2>
      <p id="submit-description" className="mt-1 text-sm text-slate-600">
        Review your answers by subject before submitting. You can return to the test to make changes.
      </p>
      <div className="mt-5 grid gap-3 md:grid-cols-3">
        {sections.map(({ subject, total, counts }) => {
          const answered = counts.answered + counts["answered-marked"];
          return (
            <section key={subject} aria-label={`${subject} summary`} className="overflow-hidden rounded-lg border border-slate-200">
              <div className="bg-[#e5eff6] px-3 py-2.5">
                <h3 className="font-bold text-brand-navy">{subject}</h3>
                <p className="mt-0.5 text-xs text-slate-700">{answered} of {total} answered · {total - answered} left unanswered</p>
              </div>
              <dl className="space-y-2 px-3 py-3 text-xs text-slate-700">
                {LEGEND_STATUSES.map((status) => (
                  <div key={status} className="flex items-center justify-between gap-2">
                    <dt>{status === "answered" ? "Answered only" : QUESTION_STATUSES[status].label}</dt>
                    <dd>
                      <StatusTile status={status} value={counts[status]} compact />
                      <span className="sr-only">{counts[status]}</span>
                    </dd>
                  </div>
                ))}
              </dl>
            </section>
          );
        })}
      </div>
      <div className="mt-5 flex flex-wrap justify-end gap-2">
        <Button type="button" variant="secondary" onClick={onCancel}>Continue test</Button>
        <Button type="button" onClick={onConfirm}>Yes, submit test</Button>
      </div>
    </dialog>
  );
}

function QuestionRemediationDrawer({
  studentId,
  questionId,
  selectedOption,
}: {
  studentId: string;
  questionId: string;
  selectedOption?: string | null;
}) {
  const [open, setOpen] = useState(false);
  const [lang, setLang] = useState<"en" | "hi">("en");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [data, setData] = useState<SocraticRemediation | null>(null);

  async function fetchHint(targetLang: "en" | "hi") {
    setLoading(true);
    setError("");
    try {
      const res = await getQuestionRemediation(studentId, questionId, selectedOption, targetLang);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load NCERT guidance.");
    } finally {
      setLoading(false);
    }
  }

  function handleToggle() {
    if (!open && !data) {
      void fetchHint(lang);
    }
    setOpen((prev) => !prev);
  }

  function handleLanguageChange(nextLang: "en" | "hi") {
    setLang(nextLang);
    if (open) {
      void fetchHint(nextLang);
    }
  }

  return (
    <div className="mt-3 border-t border-slate-100 pt-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          onClick={handleToggle}
          className="inline-flex items-center gap-1.5 rounded-lg border border-brand-blue/30 bg-brand-blue/5 px-3 py-1.5 text-xs font-semibold text-brand-blue transition hover:bg-brand-blue hover:text-white"
        >
          <span>{open ? "Hide AI NCERT Hint" : "AI NCERT Hint & Trap Analysis"}</span>
        </button>
        {open && (
          <div className="inline-flex rounded-full border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => handleLanguageChange("en")}
              className={`rounded-full px-2 py-0.5 font-semibold ${lang === "en" ? "bg-brand-navy text-white" : "text-slate-600"}`}
            >
              EN
            </button>
            <button
              type="button"
              onClick={() => handleLanguageChange("hi")}
              className={`rounded-full px-2 py-0.5 font-semibold ${lang === "hi" ? "bg-brand-navy text-white" : "text-slate-600"}`}
            >
              हिंदी
            </button>
          </div>
        )}
      </div>

      {open && (
        <div className="mt-3 rounded-xl border border-[#cde2ef] bg-[#f4f9fc] p-4 text-xs leading-5 text-slate-700">
          {loading && <p className="text-slate-500">Loading NCERT Socratic guidance…</p>}
          {error && <p className="text-rose-700">{error}</p>}
          {!loading && data && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-brand-navy">{data.ncert_reference}</span>
                <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-800">
                  {data.distractor_trap_taxonomy.replace(/_/g, " ")}
                </span>
              </div>

              <p className="text-slate-800">{data.misconception_diagnosis}</p>

              {data.multilingual_support && (
                <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-2.5 text-slate-800">
                  <p className="font-semibold text-amber-900">
                    {data.multilingual_support.chapter_hi} ({data.multilingual_support.trap_label_hi})
                  </p>
                  {data.multilingual_support.trap_explanation_hi && (
                    <p className="mt-1">{data.multilingual_support.trap_explanation_hi}</p>
                  )}
                  {data.multilingual_support.socratic_tip_hi && (
                    <p className="mt-1 text-slate-700">{data.multilingual_support.socratic_tip_hi}</p>
                  )}
                </div>
              )}

              {data.key_formulas.length > 0 && (
                <div>
                  <p className="font-semibold text-brand-navy">Key NCERT formulas</p>
                  <ul className="mt-1 list-disc space-y-0.5 pl-4 font-mono text-[11px] text-slate-800">
                    {data.key_formulas.slice(0, 3).map((formula, idx) => (
                      <li key={idx}>{formula}</li>
                    ))}
                  </ul>
                </div>
              )}

              {data.socratic_guiding_questions.length > 0 && (
                <div>
                  <p className="font-semibold text-brand-navy">Think through it</p>
                  <ul className="mt-1 list-disc space-y-0.5 pl-4">
                    {data.socratic_guiding_questions.map((prompt, idx) => (
                      <li key={idx}>{prompt}</li>
                    ))}
                  </ul>
                </div>
              )}

              {data.prerequisite_chain.length > 0 && (
                <p className="text-[11px] text-slate-500">
                  <span className="font-semibold text-slate-700">Prerequisites to revise:</span> {data.prerequisite_chain.join(" → ")}
                </p>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function ResultsView({
  studentId,
  review,
  totalInPaper,
  onExit,
  onStartNext,
  onPracticeTopic,
}: {
  studentId: string;
  review: PaperReviewOut;
  totalInPaper: number;
  onExit: () => void;
  onStartNext: () => void;
  onPracticeTopic?: (topicId: string) => void;
}) {
  const unanswered = Math.max(0, totalInPaper - review.total_questions);
  return (
    <div className="mx-auto flex max-w-4xl flex-col gap-6">
      <div className="rounded-2xl bg-[#102f46] p-7 text-center text-white shadow-lg sm:p-10">
        <p className="text-sm font-medium text-white/65">Paper {review.paper_number} · Result summary</p>
        <p className="mt-3 text-5xl font-bold">
          {review.correct_count}
          <span className="text-2xl text-white/55"> / {review.total_questions}</span>
        </p>
        <p className="mt-2 text-white/75">{review.score_percent}% correct</p>
        {unanswered > 0 && (
          <p className="mt-2 text-xs text-white/55">
            {unanswered} question{unanswered === 1 ? "" : "s"} left unanswered
          </p>
        )}
      </div>

      <AirEstimatePanel
        studentId={studentId}
        paperNumber={review.paper_number}
        onPracticeTopic={onPracticeTopic}
      />

      <ExamTelemetryPanel
        studentId={studentId}
        paperNumber={review.paper_number}
      />

      <div>
        <div className="mb-3">
          <h2 className="text-xl font-bold text-[#102f46]">Answer review</h2>
          <p className="mt-1 text-sm text-slate-500">
            Review the correct answer, your submitted response, and NCERT Socratic guidance on missed questions.
          </p>
        </div>
        <div className="flex flex-col gap-3">
          {review.questions.map((q, i) => (
            <Card key={q.question_id} className="p-5">
              <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Question {i + 1} · {q.topic_id}
              </p>
              <p className="mb-4 whitespace-pre-wrap text-sm leading-7 text-slate-800">{q.text}</p>
              <div className="flex flex-col gap-2">
                {q.options.map((optionText, optIdx) => {
                  const letter = OPTION_LETTERS[optIdx];
                  const correct = letter === q.correct_answer.toLowerCase();
                  const selected = letter === q.selected_option?.toLowerCase();
                  const classes = correct
                    ? "border-emerald-300 bg-emerald-50"
                    : selected
                      ? "border-rose-300 bg-rose-50"
                      : "border-slate-200";
                  return (
                    <div key={optIdx} className={`flex items-center gap-3 rounded-lg border px-3 py-2.5 text-sm ${classes}`}>
                      <span className="grid h-6 w-6 shrink-0 place-items-center rounded-full border border-slate-300 text-[11px] font-bold">
                        {letter.toUpperCase()}
                      </span>
                      <span className="flex-1 text-slate-700">{optionText}</span>
                      {correct && <span className="text-[11px] font-bold text-emerald-700">Correct answer</span>}
                      {selected && !correct && <span className="text-[11px] font-bold text-rose-700">Your answer</span>}
                    </div>
                  );
                })}
              </div>
              {!q.is_correct && (
                <QuestionRemediationDrawer
                  studentId={studentId}
                  questionId={q.question_id}
                  selectedOption={q.selected_option}
                />
              )}
            </Card>
          ))}
        </div>
      </div>

      <div className="flex flex-col justify-center gap-3 pb-6 sm:flex-row">
        <Button variant="secondary" onClick={onExit}>Back to dashboard</Button>
        <Button onClick={onStartNext}>Start another paper</Button>
      </div>
    </div>
  );
}

function InitialAssessmentResults({
  result,
  onContinue,
}: {
  result: InitialAssessment;
  onContinue: () => void;
}) {
  return (
    <div className="mx-auto flex min-h-full max-w-2xl items-center justify-center">
      <Card className="w-full p-7 text-center shadow-2xl sm:p-10">
        <div className="mx-auto grid h-14 w-14 place-items-center rounded-full bg-emerald-50 text-2xl text-emerald-600">
          ✓
        </div>
        <p className="mt-5 text-sm font-medium text-slate-500">Initial assessment complete</p>
        <h1 className="mt-2 text-3xl font-bold text-[#102f46]">Your baseline is ready</h1>
        <p className="mx-auto mt-3 max-w-md text-sm leading-6 text-slate-600">
          Your score has been saved. View your dashboard to see your subject and topic analysis.
        </p>
        <div className="mt-7 grid gap-3 sm:grid-cols-3">
          <div className="rounded-lg bg-slate-50 p-4">
            <p className="text-2xl font-bold text-[#102f46]">{result.total_questions}</p>
            <p className="text-xs text-slate-500">Total questions</p>
          </div>
          <div className="rounded-lg bg-slate-50 p-4">
            <p className="text-2xl font-bold text-[#102f46]">{result.correct_count}</p>
            <p className="text-xs text-slate-500">Correct answers</p>
          </div>
          <div className="rounded-lg bg-slate-50 p-4">
            <p className="text-2xl font-bold text-[#1472a5]">{result.score_percent}%</p>
            <p className="text-xs text-slate-500">Score</p>
          </div>
        </div>
        <Button onClick={onContinue} className="mt-7 !px-8">
          View dashboard analysis
        </Button>
      </Card>
    </div>
  );
}
