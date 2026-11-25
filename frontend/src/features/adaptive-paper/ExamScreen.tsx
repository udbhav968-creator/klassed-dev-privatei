import { useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError } from "../../lib/api";
import {
  OPTION_LETTERS,
  type InitialAssessment,
  type OptionLetter,
  type PaperReviewOut,
  type QuestionOut,
} from "../../types";
import { Card } from "../../components/ui/Card";
import { Button } from "../../components/ui/Button";
import { loadPaper } from "../../lib/mlApi";
import type { PaperSource } from "../../types/ml";

interface ExamScreenProps {
  studentId: string;
  paperNumber: number;
  onExit: () => void;
  onStartNext: () => void;
  initialAssessment?: boolean;
  source?: PaperSource;
}

type LoadState = "loading" | "ready" | "error" | "empty" | "submitting" | "submit-error" | "results";
type QuestionStatus = "not-visited" | "not-answered" | "answered" | "marked" | "answered-marked";

const formatTime = (seconds: number) => {
  const safe = Math.max(0, seconds);
  const hours = Math.floor(safe / 3600).toString().padStart(2, "0");
  const minutes = Math.floor((safe % 3600) / 60).toString().padStart(2, "0");
  const secs = (safe % 60).toString().padStart(2, "0");
  return `${hours}:${minutes}:${secs}`;
};

export function ExamScreen({
  studentId,
  paperNumber,
  onExit,
  onStartNext,
  initialAssessment = false,
  source,
}: ExamScreenProps) {
  const [questions, setQuestions] = useState<QuestionOut[]>([]);
  const [loadState, setLoadState] = useState<LoadState>("loading");
  const [errorMessage, setErrorMessage] = useState("");
  const [index, setIndex] = useState(0);
  const [answers, setAnswers] = useState<Record<number, number>>({});
  const [visited, setVisited] = useState<Set<number>>(() => new Set([0]));
  const [marked, setMarked] = useState<Set<number>>(() => new Set());
  const [review, setReview] = useState<PaperReviewOut | null>(null);
  const [initialResult, setInitialResult] = useState<InitialAssessment | null>(null);
  const [confirmingSubmit, setConfirmingSubmit] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [isFullscreen, setIsFullscreen] = useState(Boolean(document.fullscreenElement));
  const [paletteOpen, setPaletteOpen] = useState(false);
  const firstVisitedAt = useRef<Record<number, number>>({});
  const examStartedAt = useRef<number>(Date.now());
  const sourceKey = source ? (source.kind === "topic" ? `topic:${source.topicId}` : source.kind) : "full";

  useEffect(() => {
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
        setQuestions(nextQuestions);
        setLoadState(nextQuestions.length === 0 ? "empty" : "ready");
        examStartedAt.current = Date.now();
      })
      .catch((err) => {
        if (cancelled) return;
        setErrorMessage(err instanceof ApiError ? err.message : "Something went wrong while loading the paper.");
        setLoadState("error");
      });
    return () => { cancelled = true; };
  }, [initialAssessment, studentId, sourceKey]);

  useEffect(() => {
    if (loadState !== "ready" && loadState !== "submit-error") return;
    const timer = window.setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - examStartedAt.current) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [loadState]);

  useEffect(() => {
    const syncFullscreen = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", syncFullscreen);
    return () => document.removeEventListener("fullscreenchange", syncFullscreen);
  }, []);

  useEffect(() => {
    if (loadState !== "ready" || !questions[index]) return;
    if (!(index in firstVisitedAt.current)) firstVisitedAt.current[index] = Date.now();
    setVisited((prev) => new Set(prev).add(index));
  }, [index, loadState, questions]);

  const current = questions[index];
  const answeredCount = Object.keys(answers).length;
  const unansweredCount = Math.max(0, questions.length - answeredCount);
  const markedCount = marked.size;
  const notVisitedCount = Math.max(0, questions.length - visited.size);
  const progressPercent = questions.length ? Math.round((answeredCount / questions.length) * 100) : 0;
  const sections = useMemo(() => {
    const starts = new Map<string, number>();
    questions.forEach((question, questionIndex) => {
      if (question.subject && !starts.has(question.subject)) starts.set(question.subject, questionIndex);
    });
    return [...starts.entries()];
  }, [questions]);

  const statusCounts = useMemo(() => {
    const counts = { answered: 0, marked: 0, unanswered: 0, notVisited: 0 };
    questions.forEach((_, questionIndex) => {
      const hasAnswer = questionIndex in answers;
      const isMarked = marked.has(questionIndex);
      if (hasAnswer && isMarked) counts.marked += 1;
      else if (hasAnswer) counts.answered += 1;
      else if (isMarked) counts.marked += 1;
      else if (visited.has(questionIndex)) counts.unanswered += 1;
      else counts.notVisited += 1;
    });
    return counts;
  }, [answers, marked, questions, visited]);

  function goTo(nextIndex: number) {
    if (nextIndex < 0 || nextIndex >= questions.length) return;
    setIndex(nextIndex);
    setPaletteOpen(false);
  }

  function selectOption(optionIndex: number) {
    setAnswers((prev) => ({ ...prev, [index]: optionIndex }));
  }

  function clearResponse() {
    setAnswers((prev) => {
      const next = { ...prev };
      delete next[index];
      return next;
    });
  }

  function toggleMarkForReview() {
    setMarked((prev) => {
      const next = new Set(prev);
      if (next.has(index)) next.delete(index);
      else next.add(index);
      return next;
    });
    if (index < questions.length - 1) goTo(index + 1);
  }

  async function toggleFullscreen() {
    try {
      if (!document.fullscreenElement) await document.documentElement.requestFullscreen();
      else await document.exitFullscreen();
    } catch {
      setErrorMessage("Fullscreen mode was blocked by your browser. You can continue in the current window.");
    }
  }

  async function handleSubmitPaper() {
    setConfirmingSubmit(false);
    setLoadState("submitting");
    setErrorMessage("");
    try {
      if (initialAssessment) {
        const initialAnswers = questions.map((question, questionIndex) => {
          const optionIndex = answers[questionIndex];
          const visitedAt = firstVisitedAt.current[questionIndex] ?? Date.now();
          return {
            question_id: question.question_id,
            selected_option: optionIndex === undefined ? null : OPTION_LETTERS[optionIndex],
            time_taken_seconds: Math.max(0, Math.round((Date.now() - visitedAt) / 1000)),
          };
        });
        const result = await api.submitInitialAssessment(studentId, initialAnswers);
        setInitialResult(result);
        if (document.fullscreenElement) await document.exitFullscreen().catch(() => undefined);
        onExit();
        return;
      }

      // Keep submissions sequential: each attempt can update the topic state machine.
      for (const [qIndexStr, optionIndex] of Object.entries(answers)) {
        const qIndex = Number(qIndexStr);
        const question = questions[qIndex];
        if (!question) continue;
        const visitedAt = firstVisitedAt.current[qIndex] ?? Date.now();
        const timeTaken = Math.max(1, Math.round((Date.now() - visitedAt) / 1000));
        const letter: OptionLetter = OPTION_LETTERS[optionIndex];
        await api.submitAttempt({
          student_id: studentId,
          question_id: question.question_id,
          paper_number: paperNumber,
          selected_option: letter,
          time_taken_seconds: timeTaken,
        });
      }
      const reviewData = await api.getPaperReview(studentId, paperNumber);
      setReview(reviewData);
      setLoadState("results");
      if (document.fullscreenElement) await document.exitFullscreen().catch(() => undefined);
    } catch (err) {
      setErrorMessage(err instanceof ApiError ? err.message : "Couldn't submit your paper. Please try again.");
      setLoadState("submit-error");
    }
  }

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
            <Button variant="secondary" onClick={() => setLoadState("ready")}>
              Return to test
            </Button>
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
    return <div className="fixed inset-0 z-[100] overflow-y-auto bg-[#f4f6f8] p-4 sm:p-8"><ResultsView review={review} totalInPaper={questions.length} onExit={onExit} onStartNext={onStartNext}/></div>;
  }

  const currentStatus: QuestionStatus = marked.has(index)
    ? (index in answers ? "answered-marked" : "marked")
    : index in answers ? "answered" : visited.has(index) ? "not-answered" : "not-visited";

  const statusStyle: Record<QuestionStatus, string> = {
    "not-visited": "border-slate-300 bg-white text-slate-700",
    "not-answered": "border-rose-600 bg-rose-600 text-white",
    answered: "border-emerald-600 bg-emerald-600 text-white",
    marked: "border-violet-600 bg-violet-600 text-white",
    "answered-marked": "border-violet-600 bg-violet-600 text-white ring-2 ring-emerald-400 ring-offset-1",
  };

  return (
    <div className="fixed inset-0 z-[100] flex flex-col overflow-hidden bg-[#f3f5f7] text-[#1f2937]">
      {/* Exam identity and utility bar */}
      <header className="z-20 flex min-h-[66px] shrink-0 items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 py-2 shadow-sm sm:px-6">
        <div className="flex min-w-0 items-center gap-3">
          <img src="/klassed-logo.png" alt="Klassed" className="hidden h-8 max-w-[130px] object-contain sm:block"/>
          <div className="hidden h-8 w-px bg-slate-200 sm:block"/>
          <div className="min-w-0"><p className="truncate text-sm font-bold text-[#102f46] sm:text-base">{initialAssessment ? "Initial NEET Assessment" : "NEET Adaptive Practice Test"}</p><p className="text-[11px] text-slate-500">{initialAssessment ? "Baseline assessment · 180 questions" : `Paper ${paperNumber} · Computer Based Test`}</p></div>
        </div>
        <div className="flex shrink-0 items-center gap-2 sm:gap-4">
          <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5"><p className="text-[9px] font-bold uppercase tracking-wider text-slate-500">Time elapsed</p><p className="font-mono text-base font-bold tabular-nums text-[#102f46]">{formatTime(elapsedSeconds)}</p></div>
          <button type="button" onClick={toggleFullscreen} className="rounded-lg border border-slate-200 px-2 py-2 text-[10px] font-semibold text-slate-700 hover:bg-slate-50 sm:px-3 sm:text-xs">{isFullscreen ? "Exit full screen" : "Full screen"}</button>
          <button type="button" onClick={() => setConfirmingSubmit(true)} disabled={loadState === "submitting"} className="rounded-lg bg-[#1472a5] px-3 py-2 text-xs font-bold text-white hover:bg-[#0f5d89] disabled:opacity-60 sm:px-4 sm:text-sm">Submit test</button>
        </div>
      </header>

      {/* Status strip */}
      <div className="flex shrink-0 items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 py-2 sm:px-6">
        <div className="flex min-w-0 items-center gap-2"><span className="h-2 w-2 rounded-full bg-emerald-500"/><span className="truncate text-xs font-semibold text-slate-700">{initialAssessment ? "Mandatory baseline assessment" : "Adaptive mock test"}</span><span className="hidden text-xs text-slate-400 sm:inline">·</span><span className="hidden text-xs text-slate-500 sm:inline">All questions</span></div>
        <div className="flex items-center gap-3 text-[11px] text-slate-500"><span><strong className="text-slate-800">{answeredCount}</strong> answered</span><span className="hidden sm:inline">{unansweredCount} remaining</span><button type="button" onClick={() => setPaletteOpen((v) => !v)} className="rounded-md border border-slate-200 px-2.5 py-1.5 font-semibold text-[#1472a5] lg:hidden">{paletteOpen ? "Hide palette" : "Question palette"}</button></div>
      </div>

      {initialAssessment && sections.length > 0 && (
        <div className="flex shrink-0 gap-2 overflow-x-auto border-b border-slate-200 bg-white px-4 py-2 sm:px-6">
          {sections.map(([subject, startIndex]) => (
            <button
              key={subject}
              type="button"
              onClick={() => goTo(startIndex)}
              className={`shrink-0 rounded-md px-3 py-1.5 text-xs font-semibold ${
                current?.subject === subject
                  ? "bg-[#1472a5] text-white"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              {subject}
            </button>
          ))}
        </div>
      )}

      <div className="relative flex min-h-0 flex-1">
        {/* Question workspace */}
        <main className="flex min-w-0 flex-1 flex-col overflow-y-auto">
          <div className="mx-auto flex w-full max-w-[1180px] flex-1 flex-col px-4 py-4 sm:px-7 sm:py-6">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3"><div><p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Question {index + 1} <span className="font-normal">of {questions.length}</span></p><div className="mt-2 h-1.5 w-48 overflow-hidden rounded-full bg-slate-200"><div className="h-full rounded-full bg-[#1472a5] transition-all" style={{ width: `${progressPercent}%` }}/></div></div><div className="flex items-center gap-2"><span className="rounded-md bg-slate-200 px-2.5 py-1.5 text-[11px] font-semibold text-slate-700">Single correct answer</span><span className={`rounded-md px-2.5 py-1.5 text-[11px] font-semibold ${currentStatus === "answered" || currentStatus === "answered-marked" ? "bg-emerald-50 text-emerald-700" : currentStatus === "marked" ? "bg-violet-50 text-violet-700" : "bg-rose-50 text-rose-700"}`}>{currentStatus === "answered" ? "Answered" : currentStatus === "answered-marked" ? "Answered · Marked" : currentStatus === "marked" ? "Marked for review" : "Not answered"}</span></div></div>

            <section className="flex-1 rounded-xl border border-slate-200 bg-white shadow-sm">
              <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3 sm:px-7"><div><p className="text-sm font-bold text-[#102f46]">Question {index + 1}</p><p className="mt-0.5 text-[11px] text-slate-500">Topic: {current?.topic_id ?? "—"}</p></div><span className="text-[11px] font-medium text-slate-400">Question ID: {current?.question_id}</span></div>
              <div className="px-5 py-6 sm:px-8 sm:py-8"><p className="whitespace-pre-wrap text-[15px] leading-8 text-slate-800 sm:text-base">{current?.text}</p>
                <div className="mt-7 grid gap-3">
                  {current?.options.map((optionText, optionIndex) => {
                    const selected = answers[index] === optionIndex;
                    return <button key={optionIndex} type="button" aria-pressed={selected} onClick={() => selectOption(optionIndex)} className={`group flex w-full items-start gap-3 rounded-lg border px-4 py-3.5 text-left transition-colors sm:px-5 ${selected ? "border-[#1472a5] bg-[#eaf4fa]" : "border-slate-200 bg-white hover:border-slate-400 hover:bg-slate-50"}`}><span className={`mt-0.5 grid h-7 w-7 shrink-0 place-items-center rounded-full border text-xs font-bold ${selected ? "border-[#1472a5] bg-[#1472a5] text-white" : "border-slate-300 bg-white text-slate-600 group-hover:border-slate-500"}`}>{OPTION_LETTERS[optionIndex].toUpperCase()}</span><span className={`pt-0.5 text-sm leading-6 sm:text-[15px] ${selected ? "font-semibold text-[#102f46]" : "text-slate-700"}`}>{optionText}</span></button>;
                  })}
                </div>
              </div>
            </section>

            <div className="mt-4 flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-3 shadow-sm sm:flex-row sm:items-center sm:justify-between sm:px-4">
              <div className="flex flex-wrap gap-2"><Button variant="secondary" onClick={clearResponse} disabled={!(index in answers)} className="!px-3 !py-2 !text-xs">Clear response</Button><Button variant="secondary" onClick={toggleMarkForReview} className="!border-violet-200 !px-3 !py-2 !text-xs !text-violet-700 hover:!bg-violet-50">{marked.has(index) ? "Unmark review" : "Mark for review"}</Button></div>
              <div className="flex items-center justify-between gap-2 sm:justify-end"><Button variant="secondary" onClick={() => goTo(index - 1)} disabled={index === 0} className="!px-4 !py-2 !text-xs">Previous</Button><Button onClick={() => goTo(index + 1)} disabled={index === questions.length - 1 || loadState === "submitting"} className="!px-5 !py-2 !text-xs">Save &amp; Next <span aria-hidden="true">→</span></Button></div>
            </div>
            {loadState === "submitting" && <p className="mt-3 text-center text-sm font-medium text-[#1472a5]">Submitting your responses. Please do not close this window…</p>}
          </div>
        </main>

        {/* Right question palette */}
        <aside className={`${paletteOpen ? "flex" : "hidden"} absolute inset-y-0 right-0 z-10 w-[min(88vw,340px)] flex-col border-l border-slate-200 bg-white shadow-xl lg:static lg:flex lg:w-[310px] lg:shrink-0 lg:shadow-none`}>
          <div className="border-b border-slate-200 px-5 py-4"><div className="flex items-center justify-between"><h2 className="text-sm font-bold text-[#102f46]">Question palette</h2><button type="button" onClick={() => setPaletteOpen(false)} className="text-xs font-semibold text-slate-500 lg:hidden">Close</button></div><p className="mt-1 text-xs text-slate-500">Select a question to navigate</p></div>
          <div className="grid grid-cols-2 gap-x-3 gap-y-2 border-b border-slate-100 px-4 py-4 text-[10px] text-slate-600"><Legend color="bg-emerald-600" label="Answered"/><Legend color="bg-rose-600" label="Not answered"/><Legend color="bg-violet-600" label="Marked for review"/><Legend color="bg-white border border-slate-300" label="Not visited"/><Legend color="bg-violet-600 ring-2 ring-emerald-400 ring-offset-1" label="Answered & marked"/></div>
          <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4"><div className="grid grid-cols-5 gap-2">{questions.map((_, questionIndex) => { const hasAnswer = questionIndex in answers; const isMarked = marked.has(questionIndex); const status: QuestionStatus = isMarked ? (hasAnswer ? "answered-marked" : "marked") : hasAnswer ? "answered" : visited.has(questionIndex) ? "not-answered" : "not-visited"; return <button key={questionIndex} type="button" aria-label={`Go to question ${questionIndex + 1}, ${status.replace(/-/g, " ")}`} aria-current={questionIndex === index ? "step" : undefined} onClick={() => goTo(questionIndex)} className={`relative grid aspect-square place-items-center rounded-md border text-xs font-bold transition hover:brightness-95 ${statusStyle[status]} ${questionIndex === index ? "outline outline-2 outline-[#1472a5] outline-offset-2" : ""}`}>{questionIndex + 1}</button>; })}</div></div>
          <div className="border-t border-slate-200 bg-slate-50 p-4"><div className="mb-3 grid grid-cols-2 gap-2 text-center"><div className="rounded-lg bg-white p-2"><p className="text-lg font-bold text-emerald-700">{statusCounts.answered}</p><p className="text-[10px] text-slate-500">Answered</p></div><div className="rounded-lg bg-white p-2"><p className="text-lg font-bold text-rose-600">{statusCounts.unanswered + statusCounts.notVisited}</p><p className="text-[10px] text-slate-500">Unanswered</p></div><div className="rounded-lg bg-white p-2"><p className="text-lg font-bold text-violet-700">{markedCount}</p><p className="text-[10px] text-slate-500">Marked</p></div><div className="rounded-lg bg-white p-2"><p className="text-lg font-bold text-slate-700">{notVisitedCount}</p><p className="text-[10px] text-slate-500">Not visited</p></div></div><Button onClick={() => setConfirmingSubmit(true)} disabled={loadState === "submitting"} className="w-full !py-3">{loadState === "submitting" ? "Submitting…" : "Submit test"}</Button><p className="mt-2 text-center text-[10px] text-slate-400">Review your responses before submitting</p></div>
        </aside>
      </div>

      {confirmingSubmit && <ConfirmSubmitDialog total={questions.length} answeredCount={answeredCount} unansweredCount={unansweredCount} markedCount={markedCount} onCancel={() => setConfirmingSubmit(false)} onConfirm={handleSubmitPaper}/>}
    </div>
  );
}

function Legend({ color, label }: { color: string; label: string }) {
  return <div className="flex items-center gap-2"><span className={`h-3 w-3 shrink-0 rounded-sm ${color}`}/><span>{label}</span></div>;
}

function ConfirmSubmitDialog({ total, answeredCount, unansweredCount, markedCount, onCancel, onConfirm }: { total: number; answeredCount: number; unansweredCount: number; markedCount: number; onCancel: () => void; onConfirm: () => void }) {
  return <div className="fixed inset-0 z-[120] grid place-items-center bg-slate-950/55 p-4" role="presentation"><div role="dialog" aria-modal="true" aria-labelledby="submit-title" className="w-full max-w-md rounded-2xl bg-white p-6 shadow-2xl"><div className="mb-4 flex h-11 w-11 items-center justify-center rounded-full bg-amber-50 text-xl text-amber-600">?</div><h2 id="submit-title" className="text-lg font-bold text-[#102f46]">Submit your test?</h2><p className="mt-2 text-sm leading-6 text-slate-500">Please review your response summary. Once submitted, you cannot change your answers.</p><div className="mt-5 grid grid-cols-2 gap-2 sm:grid-cols-4">{[[answeredCount, "Answered"], [unansweredCount, "Unanswered"], [markedCount, "Marked"], [total, "Total"]].map(([value, label]) => <div key={label} className="rounded-lg bg-slate-50 p-3 text-center"><p className="text-xl font-bold text-[#102f46]">{value}</p><p className="mt-1 text-[10px] text-slate-500">{label}</p></div>)}</div><div className="mt-6 flex flex-col-reverse gap-2 sm:flex-row sm:justify-end"><Button variant="secondary" onClick={onCancel}>Continue test</Button><Button onClick={onConfirm}>Yes, submit test</Button></div></div></div>;
}

function ResultsView({ review, totalInPaper, onExit, onStartNext }: { review: PaperReviewOut; totalInPaper: number; onExit: () => void; onStartNext: () => void }) {
  const unanswered = Math.max(0, totalInPaper - review.total_questions);
  return <div className="mx-auto flex max-w-4xl flex-col gap-6"><div className="rounded-2xl bg-[#102f46] p-7 text-center text-white shadow-lg sm:p-10"><p className="text-sm font-medium text-white/65">Paper {review.paper_number} · Result summary</p><p className="mt-3 text-5xl font-bold">{review.correct_count}<span className="text-2xl text-white/55"> / {review.total_questions}</span></p><p className="mt-2 text-white/75">{review.score_percent}% correct</p>{unanswered > 0 && <p className="mt-2 text-xs text-white/55">{unanswered} question{unanswered === 1 ? "" : "s"} left unanswered</p>}</div><div><div className="mb-3"><h2 className="text-xl font-bold text-[#102f46]">Answer review</h2><p className="mt-1 text-sm text-slate-500">Review the correct answer and your submitted response.</p></div><div className="flex flex-col gap-3">{review.questions.map((q, i) => <Card key={q.question_id} className="p-5"><p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Question {i + 1} · {q.topic_id}</p><p className="mb-4 whitespace-pre-wrap text-sm leading-7 text-slate-800">{q.text}</p><div className="flex flex-col gap-2">{q.options.map((optionText, optIdx) => { const letter = OPTION_LETTERS[optIdx]; const correct = letter === q.correct_answer; const selected = letter === q.selected_option; const classes = correct ? "border-emerald-300 bg-emerald-50" : selected ? "border-rose-300 bg-rose-50" : "border-slate-200"; return <div key={optIdx} className={`flex items-center gap-3 rounded-lg border px-3 py-2.5 text-sm ${classes}`}><span className="grid h-6 w-6 shrink-0 place-items-center rounded-full border border-slate-300 text-[11px] font-bold">{letter.toUpperCase()}</span><span className="flex-1 text-slate-700">{optionText}</span>{correct && <span className="text-[11px] font-bold text-emerald-700">Correct answer</span>}{selected && !correct && <span className="text-[11px] font-bold text-rose-700">Your answer</span>}</div>; })}</div></Card>)}</div></div><div className="flex flex-col justify-center gap-3 pb-6 sm:flex-row"><Button variant="secondary" onClick={onExit}>Back to dashboard</Button><Button onClick={onStartNext}>Start another paper</Button></div></div>;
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
