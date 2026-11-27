import { useEffect, useState } from "react";
import { AppShell } from "./components/layout/AppShell";
import { Dashboard } from "./features/dashboard/Dashboard";
import { ExamScreen } from "./features/adaptive-paper/ExamScreen";
import { readExamDraft } from "./features/adaptive-paper/examSession";
import { InitialAssessmentInstructionsPage } from "./features/adaptive-paper/InitialAssessmentInstructionsPage";
import { AuthPage } from "./features/auth/AuthPage";
import { OnboardingPage } from "./features/auth/OnboardingPage";
import { GuidePage } from "./features/guide/GuidePage";
import { TopicPicker } from "./features/ml/TopicPicker";
import { loadSession, clearSession } from "./lib/session";
import { api } from "./lib/api";
import type { Student } from "./types/auth";
import type { PaperSource } from "./types/ml";

type View = "dashboard" | "tests" | "analytics" | "guide" | "settings" | "exam";
const ASSESSMENT_INSTRUCTIONS_KEY = "klassed.pendingAssessmentInstructions";

export default function App() {
  const [student, setStudent] = useState<Student | null>(null);
  const [checkingSession, setCheckingSession] = useState(true);
  const [assessmentCheckComplete, setAssessmentCheckComplete] = useState(false);
  const [assessmentRequired, setAssessmentRequired] = useState(false);
  const [instructionsStudentId, setInstructionsStudentId] = useState<string | null>(null);
  const showAssessmentInstructions = instructionsStudentId === student?.student_id;

  const [view, setView] = useState<View>("dashboard");
  // Bumping this forces ExamScreen to request a fresh paper.
  const [paperRunId, setPaperRunId] = useState(0);
  const [paperSource, setPaperSource] = useState<PaperSource>({ kind: "full" });
  const [topicPickerOpen, setTopicPickerOpen] = useState(false);

  useEffect(() => {
    const savedStudent = loadSession();
    setStudent(savedStudent);
    const savedPaper = savedStudent && readExamDraft(savedStudent.student_id, false);
    if (savedPaper) {
      setPaperRunId(savedPaper.paperNumber - 1);
      setPaperSource(savedPaper.source ?? { kind: "full" });
      setView("exam");
    }
    setInstructionsStudentId(sessionStorage.getItem(ASSESSMENT_INSTRUCTIONS_KEY));
    setAssessmentCheckComplete(false);
    setAssessmentRequired(false);
    setCheckingSession(false);
  }, []);

  useEffect(() => {
    if (!student?.onboarded || showAssessmentInstructions) {
      setAssessmentCheckComplete(false);
      setAssessmentRequired(false);
      return;
    }

    if (readExamDraft(student.student_id, true)) {
      setAssessmentRequired(true);
      setAssessmentCheckComplete(true);
      return;
    }

    let cancelled = false;
    setAssessmentCheckComplete(false);
    api.getInitialAssessment(student.student_id)
      .then((assessment) => {
        if (cancelled) return;
        setAssessmentRequired(
          assessment.status === "eligible" ||
          assessment.status === "in_progress" ||
          assessment.status === "pending_onboarding"
        );
        setAssessmentCheckComplete(true);
      })
      .catch(() => {
        if (cancelled) return;
        setAssessmentRequired(false);
        setAssessmentCheckComplete(true);
      });

    return () => { cancelled = true; };
  }, [student, showAssessmentInstructions]);

  function startPaper(source: PaperSource) {
    setPaperSource(source);
    setPaperRunId((n) => n + 1);
    setTopicPickerOpen(false);
    setView("exam");
  }

  function handleStartPaper() {
    startPaper({ kind: "full" });
  }

  function handleStartAdaptive() {
    startPaper({ kind: "adaptive" });
  }

  function handleStartTopic(topicId: string) {
    startPaper({ kind: "topic", topicId });
  }

  function handleAuthenticated(nextStudent: Student) {
    sessionStorage.removeItem(ASSESSMENT_INSTRUCTIONS_KEY);
    setInstructionsStudentId(null);
    setAssessmentCheckComplete(false);
    setAssessmentRequired(false);
    setStudent(nextStudent);
  }

  function handleSwitchAccount() {
    clearSession();
    setStudent(null);
    setView("dashboard");
    setPaperRunId(0);
    setAssessmentCheckComplete(false);
    setAssessmentRequired(false);
  }

  // Still restoring (or failing to restore) a session from localStorage —
  // render nothing for a tick rather than flashing the auth screen.
  if (checkingSession) {
    return null;
  }

  // No real student yet -> signup/login. Replaces the old hardcoded
  // DEV_STUDENT_ID entirely; everything below this now uses a real row
  // from the students table.
  if (!student) {
    return <AuthPage onAuthenticated={handleAuthenticated} />;
  }

  // Signed up but hasn't answered the class / target-year questionnaire yet.
  if (!student.onboarded) {
    return (
      <OnboardingPage
        student={student}
        onComplete={(nextStudent) => {
          sessionStorage.setItem(ASSESSMENT_INSTRUCTIONS_KEY, nextStudent.student_id);
          setInstructionsStudentId(nextStudent.student_id);
          setAssessmentCheckComplete(false);
          setAssessmentRequired(false);
          setStudent(nextStudent);
        }}
      />
    );
  }

  if (showAssessmentInstructions) {
    return (
      <InitialAssessmentInstructionsPage
        onStart={() => {
          sessionStorage.removeItem(ASSESSMENT_INSTRUCTIONS_KEY);
          setInstructionsStudentId(null);
        }}
      />
    );
  }

  function TestCard({
    title,
    description,
    action,
    onAction,
    disabled = false,
  }: {
    title: string;
    description: string;
    action: string;
    onAction?: () => void;
    disabled?: boolean;
  }) {
    return (
      <article className="rounded-2xl border border-midnight-900/[0.08] bg-white p-5 shadow-card">
        <h2 className="text-lg font-semibold text-midnight-950">{title}</h2>
        <p className="mt-2 min-h-12 text-sm leading-6 text-midnight-700/65">{description}</p>
        <button
          type="button"
          onClick={onAction}
          disabled={disabled}
          className="mt-5 w-full rounded-xl bg-midnight-950 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-midnight-800 disabled:cursor-not-allowed disabled:bg-midnight-900/15 disabled:text-midnight-700/50"
        >
          {action}
        </button>
      </article>
    );
  }

  function PlaceholderSection({
    title,
    description,
  }: {
    title: string;
    description: string;
  }) {
    return (
      <section className="rounded-2xl border border-midnight-900/[0.08] bg-white p-6 sm:p-8">
        <p className="text-xs font-semibold uppercase tracking-wider text-brand-blue">Klassed</p>
        <h1 className="mt-2 text-2xl font-semibold text-midnight-950">{title}</h1>
        <p className="mt-3 max-w-xl text-sm leading-6 text-midnight-700/65">{description}</p>
        <div className="mt-6 rounded-xl border border-dashed border-midnight-900/15 bg-midnight-900/[0.02] px-5 py-8 text-center text-sm text-midnight-700/55">
          This section is ready for its full implementation.
        </div>
      </section>
    );
  }

  if (!assessmentCheckComplete) {
    return null;
  }

  if (assessmentRequired) {
    return (
      <ExamScreen
        initialAssessment
        studentId={student.student_id}
        paperNumber={0}
        onExit={() => {
          setAssessmentRequired(false);
          setAssessmentCheckComplete(true);
          setView("dashboard");
        }}
        onStartNext={() => undefined}
      />
    );
  }

  return (
    <AppShell
      activeView={view}
      onNavigate={setView}
      studentId={student.student_id}
      onLogout={handleSwitchAccount}
    >
      {view === "dashboard" && (
        <Dashboard
          studentId={student.student_id}
          onStartPaper={handleStartPaper}
          onPracticeTopic={handleStartTopic}
        />
      )}
      {view === "exam" && (
        <ExamScreen
          key={paperRunId}
          studentId={student.student_id}
          paperNumber={paperRunId + 1}
          source={paperSource}
          onExit={() => setView("dashboard")}
          onStartNext={() => startPaper(paperSource)}
          onPracticeTopic={handleStartTopic}
        />
      )}
      {view === "tests" && (
        <section className="space-y-6">
          <div className="rounded-2xl bg-midnight-950 p-6 text-white sm:p-8">
            <p className="text-xs font-semibold uppercase tracking-wider text-white/60">Test centre</p>
            <h1 className="mt-2 text-2xl font-semibold sm:text-3xl">Choose how you want to practice</h1>
            <p className="mt-2 max-w-2xl text-sm leading-6 text-white/65">Select an assessment mode and continue your NEET preparation.</p>
          </div>
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            <TestCard title="Adaptive test" description="Personalised practice based on your topic mastery." action="Start practice" onAction={handleStartAdaptive} />
            <TestCard title="Topic-wise test" description="Practice one subject, chapter, or topic." action="Choose a topic" onAction={() => setTopicPickerOpen(true)} />
            <TestCard title="Full CBT test" description="A complete 180-question NEET-style examination." action="Start full CBT" onAction={handleStartPaper} />
          </div>
          {topicPickerOpen && (
            <TopicPicker onPick={handleStartTopic} onClose={() => setTopicPickerOpen(false)} />
          )}
        </section>
      )}
      {view === "analytics" && (
        <Dashboard
          studentId={student.student_id}
          onStartPaper={handleStartPaper}
          onPracticeTopic={handleStartTopic}
        />
      )}
      {view === "guide" && (
        <GuidePage />
      )}
      {view === "settings" && (
        <PlaceholderSection
          title="Settings"
          description="Manage your profile, membership information, and account preferences."
        />
      )}
    </AppShell>
  );
}
