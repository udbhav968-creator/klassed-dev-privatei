import { useEffect, useMemo, useState, type ReactNode } from "react";
import { api, ApiError } from "../../lib/api";
import type { Analytics, InitialAssessment, RecentAttempt, TopicState } from "../../types";
import { Card } from "../../components/ui/Card";
import { Button } from "../../components/ui/Button";
import { AirEstimatePanel } from "../ml/AirEstimatePanel";
import { StudyPlanPanel } from "../ml/StudyPlanPanel";
import { DifficultyBadge, PaceBadge } from "../../components/ui/Badge";

type LoadState = "loading" | "ready" | "error";
type DashboardTab = "overview" | "study-plan" | "subjects" | "topics" | "activity";
const subjectOrder = ["Physics", "Chemistry", "Biology"];

export function Dashboard({
  studentId,
  onStartPaper,
  onPracticeTopic,
}: {
  studentId: string;
  onStartPaper: () => void;
  onPracticeTopic?: (topicId: string) => void;
}) {
  const [topics, setTopics] = useState<TopicState[]>([]);
  const [analytics, setAnalytics] = useState<Analytics | null>(null);
  const [initialAssessment, setInitialAssessment] = useState<InitialAssessment | null>(null);
  const [loadState, setLoadState] = useState<LoadState>("loading");
  const [errorMessage, setErrorMessage] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);
  const [activeTab, setActiveTab] = useState<DashboardTab>("overview");
  const [topicQuery, setTopicQuery] = useState("");
  const [topicLevel, setTopicLevel] = useState("all");
  const [activityQuery, setActivityQuery] = useState("");
  const [activityResult, setActivityResult] = useState("all");

  useEffect(() => {
    let cancelled = false;
    setLoadState("loading");
    Promise.all([
      api.getStudentState(studentId),
      api.getAnalytics(studentId),
      api.getInitialAssessment(studentId),
    ])
      .then(([topicData, analyticsData, assessmentData]) => {
        if (cancelled) return;
        setTopics(topicData);
        setAnalytics(analyticsData);
        setInitialAssessment(assessmentData.status === "completed" ? assessmentData : null);
        setLoadState("ready");
        setErrorMessage("");
      })
      .catch((error) => {
        if (cancelled) return;
        setErrorMessage(error instanceof ApiError ? error.message : "Unable to load your preparation data.");
        setLoadState("error");
      });
    return () => { cancelled = true; };
  }, [studentId, refreshKey]);

  const subjectStats = useMemo(() => [...(analytics?.subject_breakdown ?? [])].sort((a, b) => {
    const ai = subjectOrder.indexOf(a.subject);
    const bi = subjectOrder.indexOf(b.subject);
    return (ai < 0 ? 99 : ai) - (bi < 0 ? 99 : bi);
  }), [analytics]);
  const recentAttempts = analytics?.recent_attempts ?? [];
  const filteredTopics = useMemo(() => topics.filter((topic) => {
    const matchesQuery = formatTopic(topic.topic_id).toLowerCase().includes(topicQuery.toLowerCase());
    return matchesQuery && (topicLevel === "all" || topic.level === topicLevel);
  }), [topics, topicQuery, topicLevel]);
  const filteredAttempts = useMemo(() => recentAttempts.filter((attempt) => {
    const matchesQuery = formatTopic(attempt.topic_id).toLowerCase().includes(activityQuery.toLowerCase());
    const matchesResult = activityResult === "all" ||
      (activityResult === "correct" ? attempt.is_correct : !attempt.is_correct);
    return matchesQuery && matchesResult;
  }), [recentAttempts, activityQuery, activityResult]);

  if (loadState === "loading") return <LoadingDashboard />;
  if (loadState === "error" || !analytics) {
    return (
      <Card className="border-signal-incorrect/20">
        <h2 className="font-display text-xl font-semibold text-midnight-950">We couldn't load your dashboard</h2>
        <p className="mt-1 text-sm text-midnight-700/70">{errorMessage || "Please try again."}</p>
        <Button className="mt-4" onClick={() => setRefreshKey((value) => value + 1)}>Try again</Button>
      </Card>
    );
  }

  const hasAttempts = analytics.total_attempts > 0;
  const tabs: { id: DashboardTab; label: string }[] = [
    { id: "overview", label: "Overview" },
    { id: "study-plan", label: "AI Study Plan" },
    { id: "subjects", label: "Subjects" },
    { id: "topics", label: "Topic mastery" },
    { id: "activity", label: "Activity" },
  ];

  return (
    <div className="space-y-6 sm:space-y-7">
      <section className="relative overflow-hidden rounded-2xl bg-midnight-950 p-5 text-white shadow-card sm:p-7 lg:p-8">
        <div className="pointer-events-none absolute -right-14 -top-20 h-64 w-64 rounded-full border-[36px] border-brand-blue/20" />
        <div className="relative flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
          <div className="max-w-2xl">
            <span className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/10 px-3 py-1 text-xs font-medium text-white/80">
              <span className="h-1.5 w-1.5 rounded-full bg-brand-green" /> Your NEET preparation
            </span>
            <h1 className="mt-4 text-2xl font-semibold tracking-tight sm:text-3xl">Your progress, at a glance.</h1>
            <p className="mt-2 max-w-xl text-sm leading-6 text-white/65">
              Understand your practice, accuracy and topic mastery — calculated from your recorded attempts.
            </p>
          </div>
          <div className="flex shrink-0 flex-wrap gap-2">
            <Button variant="secondary" onClick={() => setRefreshKey((value) => value + 1)} className="border-white/20 bg-white/10 text-white hover:bg-white/15">↻ Refresh</Button>
            <Button onClick={onStartPaper} className="bg-brand-orange text-white hover:bg-brand-orange/90">Start practice <span aria-hidden="true">→</span></Button>
          </div>
        </div>
      </section>

      <nav aria-label="Dashboard sections" className="-mx-1 flex gap-1 overflow-x-auto px-1 pb-1">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            onClick={() => setActiveTab(tab.id)}
            className={`shrink-0 rounded-full px-4 py-2 text-sm font-medium transition ${
              activeTab === tab.id
                ? "bg-midnight-950 text-white shadow-sm"
                : "bg-white text-midnight-700 hover:bg-brand-blue/5"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      {activeTab === "overview" && (
        <AirEstimatePanel
          studentId={studentId}
          refreshKey={refreshKey}
          onPracticeTopic={onPracticeTopic}
        />
      )}

      {activeTab === "study-plan" && (
        <StudyPlanPanel
          studentId={studentId}
          refreshKey={refreshKey}
          onPracticeTopic={onPracticeTopic}
        />
      )}

      {(activeTab === "overview" || activeTab === "subjects") && (
        <section aria-label="Performance summary">
          <SectionHeading title="Performance overview" subtitle="Calculated from your saved question attempts" />
          <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
            <MetricCard label="Questions attempted" value={analytics.total_attempts.toLocaleString()} note="All recorded attempts" />
            <MetricCard label="Accuracy" value={`${Math.round(analytics.accuracy * 100)}%`} note={`${analytics.correct_attempts.toLocaleString()} correct answers`} />
            <MetricCard label="Topics practiced" value={analytics.topics_practiced.toLocaleString()} note="With recorded attempts" />
            <MetricCard label="Topics tracked" value={topics.length.toLocaleString()} note="Current mastery records" />
          </div>
          {!hasAttempts && (
            <div className="mt-4">
              <EmptyPanel title="Your performance journey starts here" body="No attempts are recorded yet. Complete a practice paper to begin." />
            </div>
          )}
        </section>
      )}

      {initialAssessment && (
        <section>
          <SectionHeading title="Initial assessment" subtitle="Your baseline NEET assessment result" />
          <Card className="p-5">
            <div className="flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <p className="text-sm font-semibold text-midnight-950">Baseline score</p>
                <p className="mt-1 text-xs text-midnight-700/60">Included in your recorded analytics.</p>
              </div>
              <div className="flex items-center gap-6">
                <div><p className="text-3xl font-semibold text-brand-blue">{initialAssessment.score_percent ?? 0}%</p><p className="text-xs text-midnight-700/60">Score</p></div>
                <div><p className="text-xl font-semibold text-midnight-950">{initialAssessment.correct_count} / {initialAssessment.total_questions}</p><p className="text-xs text-midnight-700/60">Correct answers</p></div>
              </div>
            </div>
          </Card>
        </section>
      )}

      {(activeTab === "overview" || activeTab === "subjects") && (
        <section>
          <SectionHeading title="Subject-wise analysis" subtitle="Compare correct answers against recorded attempts" />
          <div className="grid gap-4 lg:grid-cols-3">
            {subjectStats.length === 0 ? (
              <Card className="lg:col-span-3"><EmptyPanel title="No subject analysis yet" body="Subject-wise results will appear after questions are submitted." /></Card>
            ) : subjectStats.map((item) => (
              <Card key={item.subject} className="p-5">
                <div className="flex justify-between">
                  <div><p className="font-semibold text-midnight-950">{item.subject}</p><p className="mt-1 text-xs text-midnight-700/60">{item.correct} correct / {item.attempts} attempts</p></div>
                  <span className="text-lg font-semibold text-brand-blue">{Math.round(item.accuracy * 100)}%</span>
                </div>
                <div className="mt-5 h-2.5 overflow-hidden rounded-full bg-midnight-900/8"><div className="h-full rounded-full bg-brand-blue" style={{ width: `${clamp(item.accuracy * 100)}%` }} /></div>
              </Card>
            ))}
          </div>
        </section>
      )}

      {(activeTab === "overview" || activeTab === "topics") && (
        <section>
          <SectionHeading title="Topic mastery" subtitle="Your current adaptive level and recorded pace" />
          <Card className="p-5">
            <div className="mb-4 grid gap-3 sm:grid-cols-[1fr_180px]">
              <input value={topicQuery} onChange={(event) => setTopicQuery(event.target.value)} placeholder="Search a topic..." className="focus-ring rounded-xl border border-midnight-900/10 px-3 py-2.5 text-sm" />
              <select value={topicLevel} onChange={(event) => setTopicLevel(event.target.value)} className="focus-ring rounded-xl border border-midnight-900/10 px-3 py-2.5 text-sm">
                <option value="all">All levels</option><option value="basic">Basic</option><option value="medium">Medium</option><option value="advanced">Advanced</option>
              </select>
            </div>
            {filteredTopics.length === 0 ? <EmptyPanel title={topics.length ? "No matching topics" : "No topic mastery yet"} body={topics.length ? "Try changing your filters." : "Topic levels appear after practice."} /> : (
              <div className="grid gap-3 md:grid-cols-2">
                {filteredTopics.map((topic) => (
                  <div key={topic.topic_id} className="rounded-xl border border-midnight-900/[0.08] p-4">
                    <div className="mb-3 flex justify-between"><p className="font-semibold text-midnight-950">{formatTopic(topic.topic_id)}</p><DifficultyBadge level={topic.level} /></div>
                    <div className="flex justify-between"><PaceBadge pace={topic.pace_flag} /><span className="text-xs text-midnight-700/55">{topic.avg_time_ratio == null ? "Time data unavailable" : `${topic.avg_time_ratio.toFixed(2)}× expected time`}</span></div>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </section>
      )}

      {(activeTab === "overview" || activeTab === "activity") && (
        <section>
          <SectionHeading title="Recent activity" subtitle="Your latest recorded question attempts" />
          <Card className="overflow-hidden p-0">
            <div className="grid gap-2 border-b p-4 sm:grid-cols-2">
              <input value={activityQuery} onChange={(event) => setActivityQuery(event.target.value)} placeholder="Search recorded topics..." className="rounded-xl border px-3 py-2.5 text-sm" />
              <select value={activityResult} onChange={(event) => setActivityResult(event.target.value)} className="rounded-xl border px-3 py-2.5 text-sm">
                <option value="all">All results</option><option value="correct">Correct only</option><option value="incorrect">Incorrect only</option>
              </select>
            </div>
            {filteredAttempts.length === 0 ? <div className="p-5"><EmptyPanel title={recentAttempts.length ? "No attempts match these filters" : "No recent activity yet"} body={recentAttempts.length ? "Change the filters to see more recorded attempts." : "Complete a practice paper to start building your activity history."} /></div> : (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[590px] text-left text-sm">
                  <thead className="bg-midnight-900/[0.025] text-[11px] uppercase tracking-wide text-midnight-700/50"><tr><th className="px-5 py-3">Topic</th><th className="px-4 py-3">Result</th><th className="px-4 py-3">Time taken</th><th className="px-5 py-3">Date</th></tr></thead>
                  <tbody className="divide-y">{filteredAttempts.map((attempt, index) => <ActivityRow key={`${attempt.question_id}-${attempt.timestamp}-${index}`} attempt={attempt} />)}</tbody>
                </table>
              </div>
            )}
          </Card>
        </section>
      )}
    </div>
  );
}

function LoadingDashboard() {
  return <div className="space-y-6"><div className="h-44 animate-pulse rounded-2xl bg-midnight-900/5" /><div className="grid grid-cols-2 gap-3 xl:grid-cols-4">{[1,2,3,4].map((item)=><div key={item} className="h-28 animate-pulse rounded-2xl bg-midnight-900/5" />)}</div></div>;
}

function SectionHeading({ title, subtitle, action }: { title: string; subtitle: string; action?: ReactNode }) {
  return <div className="mb-3 flex items-end justify-between"><div><h2 className="text-lg font-semibold text-midnight-950 sm:text-xl">{title}</h2><p className="mt-0.5 text-sm text-midnight-700/60">{subtitle}</p></div>{action}</div>;
}

function MetricCard({ label, value, note }: { label: string; value: string; note: string }) {
  return <Card className="p-4 sm:p-5"><p className="text-sm text-midnight-700/65">{label}</p><p className="mt-3 text-2xl font-semibold text-midnight-950 sm:text-3xl">{value}</p><p className="mt-1 text-xs text-midnight-700/50">{note}</p></Card>;
}

function EmptyPanel({ title, body }: { title: string; body: string }) {
  return <div className="rounded-xl border border-dashed border-midnight-900/15 bg-midnight-900/[0.02] px-4 py-8 text-center"><p className="text-sm font-semibold text-midnight-950">{title}</p><p className="mt-1 text-xs leading-5 text-midnight-700/60">{body}</p></div>;
}

function ActivityRow({ attempt }: { attempt: RecentAttempt }) {
  return <tr><td className="px-5 py-3.5 font-medium">{formatTopic(attempt.topic_id)}</td><td className="px-4 py-3.5"><span className={attempt.is_correct ? "text-signal-correct" : "text-signal-incorrect"}>{attempt.is_correct ? "Correct" : "Incorrect"}</span></td><td className="px-4 py-3.5">{attempt.time_taken_seconds}s</td><td className="px-5 py-3.5 text-midnight-700/60">{formatDate(attempt.timestamp)}</td></tr>;
}

function formatTopic(topicId: string) {
  return topicId.replace(/[_-]+/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase()).trim();
}

function formatDate(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Date unavailable" : date.toLocaleDateString();
}

function clamp(value: number) {
  return Math.max(0, Math.min(100, value));
}
