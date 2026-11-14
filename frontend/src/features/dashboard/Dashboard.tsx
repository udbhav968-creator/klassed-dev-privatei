import { useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { api, ApiError } from "../../lib/api";
import type { Analytics, RecentAttempt, TopicState } from "../../types";
import { Card } from "../../components/ui/Card";
import { Button } from "../../components/ui/Button";
import { DifficultyBadge, PaceBadge } from "../../components/ui/Badge";

type LoadState = "loading" | "ready" | "error";
type DashboardTab = "overview" | "subjects" | "topics" | "activity";
const subjectOrder = ["Physics", "Chemistry", "Biology"];

export function Dashboard({ studentId, onStartPaper }: { studentId: string; onStartPaper: () => void }) {
  const [topics, setTopics] = useState<TopicState[]>([]);
  const [analytics, setAnalytics] = useState<Analytics | null>(null);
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
    Promise.all([api.getStudentState(studentId), api.getAnalytics(studentId)])
      .then(([topicData, analyticsData]) => {
        if (cancelled) return;
        setTopics(topicData);
        setAnalytics(analyticsData);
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
    const ai = subjectOrder.indexOf(a.subject); const bi = subjectOrder.indexOf(b.subject);
    return (ai < 0 ? 99 : ai) - (bi < 0 ? 99 : bi);
  }), [analytics]);
  const recentAttempts = analytics?.recent_attempts ?? [];
  const filteredTopics = useMemo(() => topics.filter((topic) => {
    const matchesQuery = formatTopic(topic.topic_id).toLowerCase().includes(topicQuery.toLowerCase());
    return matchesQuery && (topicLevel === "all" || topic.level === topicLevel);
  }), [topics, topicQuery, topicLevel]);
  const filteredAttempts = useMemo(() => recentAttempts.filter((attempt) => {
    const matchesQuery = formatTopic(attempt.topic_id).toLowerCase().includes(activityQuery.toLowerCase());
    const matchesResult = activityResult === "all" || (activityResult === "correct" ? attempt.is_correct : !attempt.is_correct);
    return matchesQuery && matchesResult;
  }), [recentAttempts, activityQuery, activityResult]);

  if (loadState === "loading") return <LoadingDashboard />;
  if (loadState === "error" || !analytics) return <Card className="border-signal-incorrect/20"><div className="flex flex-col items-start gap-3"><div><h2 className="font-display text-xl font-semibold text-midnight-950">We couldn't load your dashboard</h2><p className="mt-1 text-sm text-midnight-700/70">{errorMessage || "Please try again."}</p></div><Button onClick={() => setRefreshKey((v) => v + 1)}>Try again</Button></div></Card>;

  const hasAttempts = analytics.total_attempts > 0;
  const tabs: { id: DashboardTab; label: string }[] = [
    { id: "overview", label: "Overview" }, { id: "subjects", label: "Subjects" },
    { id: "topics", label: "Topic mastery" }, { id: "activity", label: "Activity" },
  ];

  return <div className="space-y-6 sm:space-y-7">
    <section className="relative overflow-hidden rounded-2xl bg-midnight-950 p-5 text-white shadow-card sm:p-7 lg:p-8">
      <div className="pointer-events-none absolute -right-14 -top-20 h-64 w-64 rounded-full border-[36px] border-brand-blue/20" />
      <div className="relative flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
        <div className="max-w-2xl">
          <span className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/10 px-3 py-1 text-xs font-medium text-white/80"><span className="h-1.5 w-1.5 rounded-full bg-brand-green"/> Your NEET preparation</span>
          <h1 className="mt-4 font-display text-2xl font-semibold tracking-tight sm:text-3xl">Your progress, at a glance.</h1>
          <p className="mt-2 max-w-xl text-sm leading-6 text-white/65">Understand your practice, accuracy and topic mastery — calculated from your recorded attempts.</p>
        </div>
        <div className="flex shrink-0 flex-wrap gap-2">
          <Button variant="secondary" onClick={() => setRefreshKey((v) => v + 1)} className="border-white/20 bg-white/10 text-white hover:bg-white/15">↻ Refresh</Button>
          <Button onClick={onStartPaper} className="bg-brand-orange text-white hover:bg-brand-orange/90">Start practice <span aria-hidden="true">→</span></Button>
        </div>
      </div>
    </section>

    <nav aria-label="Dashboard sections" className="-mx-1 flex gap-1 overflow-x-auto px-1 pb-1">
      {tabs.map((tab) => <button key={tab.id} onClick={() => setActiveTab(tab.id)} className={`shrink-0 rounded-full px-4 py-2 text-sm font-medium transition ${activeTab === tab.id ? "bg-midnight-950 text-white shadow-sm" : "bg-white text-midnight-700 hover:bg-brand-blue/5"}`}>{tab.label}</button>)}
    </nav>

    {(activeTab === "overview" || activeTab === "subjects") && <section aria-label="Performance summary">
      <SectionHeading title="Performance overview" subtitle="Calculated from your saved question attempts" action={<span className="text-xs font-medium text-brand-green-dark">● Live data</span>} />
      <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
        <MetricCard label="Questions attempted" value={analytics.total_attempts.toLocaleString()} note="All recorded attempts" icon="↗" tone="blue" />
        <MetricCard label="Accuracy" value={`${Math.round(analytics.accuracy * 100)}%`} note={`${analytics.correct_attempts.toLocaleString()} correct answers`} icon="◎" tone="green" />
        <MetricCard label="Topics practiced" value={analytics.topics_practiced.toLocaleString()} note="With recorded attempts" icon="⌘" tone="orange" />
        <MetricCard label="Topics tracked" value={topics.length.toLocaleString()} note="Current mastery records" icon="◷" tone="navy" />
      </div>
      {!hasAttempts && <EmptyPanel title="Your performance journey starts here" body="No attempts are recorded yet. Start a practice paper and your dashboard will fill with real performance data." />}
    </section>}

    {(activeTab === "overview" || activeTab === "subjects") && <section>
      <SectionHeading title="Subject-wise analysis" subtitle="Compare correct answers against recorded attempts" />
      <div className="grid gap-4 lg:grid-cols-3">
        {subjectStats.length === 0 ? <Card className="lg:col-span-3"><EmptyPanel title="No subject analysis yet" body="Subject-wise results will appear when your recorded questions are linked to subjects." /></Card> : subjectStats.map((item) => <Card key={item.subject} className="p-4 sm:p-5">
          <div className="flex items-start justify-between gap-2"><div><p className="font-semibold text-midnight-950">{item.subject}</p><p className="mt-1 text-xs text-midnight-700/60">{item.correct} correct / {item.attempts} attempts</p></div><span className="rounded-lg bg-brand-blue/10 px-2.5 py-1.5 text-lg font-semibold tabular-nums text-brand-blue">{Math.round(item.accuracy * 100)}%</span></div>
          <div className="mt-5 h-2.5 overflow-hidden rounded-full bg-midnight-900/8"><div className="h-full rounded-full bg-brand-blue transition-all duration-700" style={{ width: `${clamp(item.accuracy * 100)}%` }}/></div>
          <p className="mt-2 text-xs text-midnight-700/55">Accuracy based on {item.attempts} recorded attempts</p>
        </Card>)}
      </div>
    </section>}

    {(activeTab === "overview" || activeTab === "topics") && <section>
      <SectionHeading title="Topic mastery" subtitle="Your current adaptive level and recorded pace by topic" action={<span className="text-xs text-midnight-700/50">{topics.length} tracked</span>} />
      <Card className="p-4 sm:p-5">
        <div className="mb-4 grid gap-3 sm:grid-cols-[1fr_180px]">
          <label className="relative block"><span className="sr-only">Search topics</span><span className="pointer-events-none absolute left-3 top-2.5 text-midnight-700/45">⌕</span><input value={topicQuery} onChange={(e) => setTopicQuery(e.target.value)} placeholder="Search a topic..." className="focus-ring w-full rounded-xl border border-midnight-900/10 bg-white py-2.5 pl-9 pr-3 text-sm outline-none"/></label>
          <select value={topicLevel} onChange={(e) => setTopicLevel(e.target.value)} className="focus-ring rounded-xl border border-midnight-900/10 bg-white px-3 py-2.5 text-sm"><option value="all">All levels</option><option value="basic">Basic</option><option value="medium">Medium</option><option value="advanced">Advanced</option></select>
        </div>
        {filteredTopics.length === 0 ? <EmptyPanel title={topics.length ? "No matching topics" : "No topic mastery yet"} body={topics.length ? "Try changing your search or level filter." : "Topic levels will appear after you practise questions."}/> : <div className="grid gap-3 md:grid-cols-2">{filteredTopics.map((topic) => <div key={topic.topic_id} className="rounded-xl border border-midnight-900/[0.08] p-3.5 transition hover:border-brand-blue/30 hover:shadow-sm sm:p-4">
          <div className="mb-3 flex items-start justify-between gap-2"><p className="min-w-0 text-sm font-semibold text-midnight-950">{formatTopic(topic.topic_id)}</p><DifficultyBadge level={topic.level}/></div>
          <div className="flex flex-wrap items-center justify-between gap-2"><PaceBadge pace={topic.pace_flag}/><span className="text-xs tabular-nums text-midnight-700/55">{topic.avg_time_ratio == null ? "Time data unavailable" : `${topic.avg_time_ratio.toFixed(2)}× expected time`}</span></div>
        </div>)}</div>}
      </Card>
    </section>}

    {(activeTab === "overview" || activeTab === "activity") && <section>
      <SectionHeading title="Recent activity" subtitle="Your latest recorded question attempts" action={<span className="text-xs text-midnight-700/50">Latest {recentAttempts.length}</span>} />
      <Card className="overflow-hidden p-0">
        <div className="grid gap-2 border-b border-midnight-900/[0.07] p-4 sm:grid-cols-2 sm:p-5">
          <input value={activityQuery} onChange={(e) => setActivityQuery(e.target.value)} placeholder="Search recorded topics..." className="focus-ring rounded-xl border border-midnight-900/10 bg-white px-3 py-2.5 text-sm"/>
          <select value={activityResult} onChange={(e) => setActivityResult(e.target.value)} className="focus-ring rounded-xl border border-midnight-900/10 bg-white px-3 py-2.5 text-sm"><option value="all">All results</option><option value="correct">Correct only</option><option value="incorrect">Incorrect only</option></select>
        </div>
        {filteredAttempts.length === 0 ? <div className="p-5"><EmptyPanel title={recentAttempts.length ? "No attempts match these filters" : "No recent activity yet"} body={recentAttempts.length ? "Change the filters to see more recorded attempts." : "Complete a practice paper to start building your activity history."}/></div> : <div className="overflow-x-auto"><table className="w-full min-w-[590px] text-left text-sm"><thead className="bg-midnight-900/[0.025] text-[11px] uppercase tracking-wide text-midnight-700/50"><tr><th className="px-5 py-3 font-medium">Topic</th><th className="px-4 py-3 font-medium">Result</th><th className="px-4 py-3 font-medium">Time taken</th><th className="px-5 py-3 font-medium">Date</th></tr></thead><tbody className="divide-y divide-midnight-900/[0.06]">{filteredAttempts.map((attempt, i) => <ActivityRow key={`${attempt.question_id}-${attempt.timestamp}-${i}`} attempt={attempt}/>)}</tbody></table></div>}
      </Card>
    </section>}

    <p className="text-center text-[11px] text-midnight-700/45">Dashboard insights are calculated from your saved Klassed attempts and topic records.</p>
  </div>;
}

function LoadingDashboard() { return <div className="space-y-6" aria-label="Loading dashboard"><div className="h-44 animate-pulse rounded-2xl bg-midnight-900/5"/><div className="grid grid-cols-2 gap-3 xl:grid-cols-4">{[1,2,3,4].map((n)=><div key={n} className="h-28 animate-pulse rounded-2xl bg-midnight-900/5"/>)}</div><div className="grid gap-4 lg:grid-cols-3">{[1,2,3].map((n)=><div key={n} className="h-40 animate-pulse rounded-2xl bg-midnight-900/5"/>)}</div></div>; }
function SectionHeading({ title, subtitle, action }: { title: string; subtitle: string; action?: ReactNode }) { return <div className="mb-3 flex flex-wrap items-end justify-between gap-2"><div><h2 className="font-display text-lg font-semibold text-midnight-950 sm:text-xl">{title}</h2><p className="mt-0.5 text-sm text-midnight-700/60">{subtitle}</p></div>{action}</div>; }
function MetricCard({ label, value, note, icon, tone }: { label: string; value: string; note: string; icon: string; tone: "blue" | "green" | "orange" | "navy" }) { const tones = { blue: "bg-brand-blue/10 text-brand-blue", green: "bg-brand-green/15 text-brand-green-dark", orange: "bg-brand-orange/10 text-brand-orange", navy: "bg-midnight-900/7 text-midnight-900" }; return <Card className="p-3.5 transition duration-200 hover:-translate-y-0.5 hover:shadow-lg sm:p-5"><div className="flex items-start justify-between gap-2"><p className="text-xs font-medium leading-5 text-midnight-700/65 sm:text-sm">{label}</p><span className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-base font-semibold ${tones[tone]}`}>{icon}</span></div><p className="mt-3 font-display text-2xl font-semibold tracking-tight text-midnight-950 tabular-nums sm:text-3xl">{value}</p><p className="mt-1 text-[11px] leading-4 text-midnight-700/50 sm:text-xs">{note}</p></Card>; }
function EmptyPanel({ title, body }: { title: string; body: string }) { return <div className="rounded-xl border border-dashed border-midnight-900/15 bg-midnight-900/[0.02] px-4 py-8 text-center"><p className="text-sm font-semibold text-midnight-900">{title}</p><p className="mx-auto mt-1 max-w-sm text-xs leading-5 text-midnight-700/60">{body}</p></div>; }
function ActivityRow({ attempt }: { attempt: RecentAttempt }) { return <tr className="transition hover:bg-midnight-900/[0.02]"><td className="max-w-[260px] truncate px-5 py-3.5 font-medium text-midnight-900">{formatTopic(attempt.topic_id)}</td><td className="px-4 py-3.5"><span className={`inline-flex items-center gap-1.5 text-xs font-semibold ${attempt.is_correct ? "text-signal-correct" : "text-signal-incorrect"}`}><span className="h-1.5 w-1.5 rounded-full bg-current"/>{attempt.is_correct ? "Correct" : "Incorrect"}</span></td><td className="px-4 py-3.5 tabular-nums text-midnight-700/70">{formatDuration(attempt.time_taken_seconds)}</td><td className="whitespace-nowrap px-5 py-3.5 text-midnight-700/60">{formatDate(attempt.timestamp)}</td></tr>; }
function formatTopic(topicId: string) { return topicId.replace(/[_-]+/g, " ").replace(/\b\w/g, (char) => char.toUpperCase()); }
function formatDuration(seconds: number) { if (!Number.isFinite(seconds) || seconds < 0) return "—"; if (seconds < 60) return `${seconds}s`; return `${Math.floor(seconds / 60)}m ${seconds % 60}s`; }
function formatDate(value: string) { const date = new Date(value); return Number.isNaN(date.getTime()) ? "—" : new Intl.DateTimeFormat("en-IN", { day: "2-digit", month: "short", year: "numeric" }).format(date); }
function clamp(value: number) { return Math.max(0, Math.min(100, value)); }
