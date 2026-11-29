import { useEffect, useMemo, useState } from "react";
import { api, ApiError } from "../../lib/api";
import { getTestSessions } from "../../lib/mlApi";
import type { Analytics, PaperReviewOut } from "../../types";
import type { TestSession } from "../../types/ml";
import { Card } from "../../components/ui/Card";
import { Button } from "../../components/ui/Button";

type TestTypeFilter = "all" | "adaptive" | "topic_wise" | "full_cbt" | "initial_assessment";

const TEST_TYPE_LABELS: Record<TestTypeFilter, string> = {
  all: "All test types",
  adaptive: "Adaptive Tests",
  topic_wise: "Topic-wise Tests",
  full_cbt: "Full CBT Tests",
  initial_assessment: "Initial Assessment",
};

export function AnalyticsPage({ studentId }: { studentId: string }) {
  const [analytics, setAnalytics] = useState<Analytics | null>(null);
  const [tests, setTests] = useState<TestSession[]>([]);
  const [filter, setFilter] = useState<TestTypeFilter>("all");
  const [selectedTest, setSelectedTest] = useState<TestSession | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    Promise.all([
      api.getAnalytics(studentId),
      getTestSessions(studentId).catch(() => [] as TestSession[]),
    ])
      .then(([analyticsData, sessionData]) => {
        if (cancelled) return;
        setAnalytics(analyticsData);
        setTests(sessionData);
        setError("");
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof ApiError ? err.message : "Unable to load analytics.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => { cancelled = true; };
  }, [studentId, refreshKey]);

  const filteredTests = useMemo(
    () => tests.filter((test) => filter === "all" || test.test_type === filter),
    [filter, tests],
  );

  if (loading) {
    return (
      <div className="space-y-5" aria-label="Loading analytics">
        <div className="h-36 animate-pulse rounded-2xl bg-midnight-900/5" />
        <div className="grid gap-4 md:grid-cols-4">
          {[1, 2, 3, 4].map((item) => (
            <div key={item} className="h-28 animate-pulse rounded-2xl bg-midnight-900/5" />
          ))}
        </div>
      </div>
    );
  }

  if (error || !analytics) {
    return (
      <Card className="border-signal-incorrect/20">
        <h1 className="text-xl font-semibold text-midnight-950">Could not load analytics</h1>
        <p className="mt-1 text-sm text-midnight-700/70">{error || "Please try again."}</p>
        <Button className="mt-4" onClick={() => setRefreshKey((value) => value + 1)}>
          Try again
        </Button>
      </Card>
    );
  }

  const completedTests = tests.filter((test) => test.status === "completed");
  const averageScore = completedTests.length
    ? completedTests.reduce((sum, test) => sum + test.score_percent, 0) / completedTests.length
    : null;
  const bestScore = completedTests.length
    ? Math.max(...completedTests.map((test) => test.score_percent))
    : null;

  return (
    <div className="space-y-7">
      <section className="rounded-2xl bg-midnight-950 p-6 text-white sm:p-8">
        <p className="text-xs font-semibold uppercase tracking-wider text-white/55">Performance analysis</p>
        <h1 className="mt-2 text-2xl font-semibold sm:text-3xl">Your test analytics</h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-white/65">
          Review completed tests, subject performance, and areas that need improvement.
        </p>
      </section>

      <section aria-label="Performance summary">
        <SectionHeading title="Performance summary" subtitle="Calculated from recorded test attempts" />
        <div className="grid grid-cols-2 gap-3 xl:grid-cols-5">
          <MetricCard label="Tests attempted" value={completedTests.length.toLocaleString()} />
          <MetricCard label="Average score" value={averageScore === null ? "No data" : `${averageScore.toFixed(1)}%`} />
          <MetricCard label="Overall accuracy" value={`${Math.round(analytics.accuracy * 100)}%`} />
          <MetricCard label="Questions attempted" value={analytics.total_attempts.toLocaleString()} />
          <MetricCard label="Best test score" value={bestScore === null ? "No data" : `${bestScore.toFixed(1)}%`} />
        </div>
      </section>

      <section>
        <SectionHeading title="Test-type performance" subtitle="Scores are kept separate for each test category" />
        <div className="grid gap-4 md:grid-cols-3">
          {(["adaptive", "topic_wise", "full_cbt"] as const).map((testType) => (
            <TestTypeCard key={testType} type={testType} tests={completedTests} />
          ))}
        </div>
      </section>

      <section>
        <div className="mb-3 flex flex-wrap items-end justify-between gap-3">
          <SectionHeading title="Test history" subtitle="Complete list of your attempted tests" />
          <select
            value={filter}
            onChange={(event) => setFilter(event.target.value as TestTypeFilter)}
            className="focus-ring rounded-xl border border-midnight-900/10 bg-white px-3 py-2.5 text-sm"
            aria-label="Filter test history"
          >
            {(Object.keys(TEST_TYPE_LABELS) as TestTypeFilter[]).map((key) => (
              <option key={key} value={key}>{TEST_TYPE_LABELS[key]}</option>
            ))}
          </select>
        </div>
        <Card className="overflow-hidden p-0">
          {filteredTests.length === 0 ? (
            <div className="p-6">
              <EmptyState
                title="No test history yet"
                body="Completed tests will appear here after you submit a paper."
              />
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] text-left text-sm">
                <thead className="bg-midnight-900/[0.025] text-[11px] uppercase tracking-wide text-midnight-700/50">
                  <tr>
                    <th className="px-5 py-3 font-medium">Test</th>
                    <th className="px-4 py-3 font-medium">Type</th>
                    <th className="px-4 py-3 font-medium">Date</th>
                    <th className="px-4 py-3 font-medium">Score</th>
                    <th className="px-4 py-3 font-medium">Correct</th>
                    <th className="px-4 py-3 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-midnight-900/[0.06]">
                  {filteredTests.map((test) => (
                    <tr
                      key={test.session_id}
                      className="cursor-pointer transition hover:bg-midnight-900/[0.02]"
                      onClick={() => setSelectedTest(test)}
                    >
                      <td className="px-5 py-4 font-semibold text-midnight-950">{test.test_name}</td>
                      <td className="px-4 py-4 text-midnight-700/70">{TEST_TYPE_LABELS[test.test_type]}</td>
                      <td className="px-4 py-4 text-midnight-700/70">{formatDate(test.completed_at ?? test.started_at)}</td>
                      <td className="px-4 py-4 font-semibold text-brand-blue">{test.score_percent.toFixed(1)}%</td>
                      <td className="px-4 py-4 text-midnight-700/70">{test.correct_count} / {test.total_questions}</td>
                      <td className="px-4 py-4">
                        <StatusBadge status={test.status} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </section>

      <section>
        <SectionHeading title="Subject-wise analysis" subtitle="Performance across Physics, Chemistry, and Biology" />
        <div className="grid gap-4 lg:grid-cols-3">
          {analytics.subject_breakdown.length === 0 ? (
            <Card className="lg:col-span-3">
              <EmptyState title="No subject analysis yet" body="Subject results appear after questions are submitted." />
            </Card>
          ) : (
            analytics.subject_breakdown.map((subject) => (
              <Card key={subject.subject} className="p-5">
                <div className="flex items-start justify-between">
                  <div>
                    <p className="font-semibold text-midnight-950">{subject.subject}</p>
                    <p className="mt-1 text-xs text-midnight-700/55">
                      {subject.correct} correct / {subject.attempts} attempted
                    </p>
                  </div>
                  <p className="text-xl font-semibold text-brand-blue">
                    {Math.round(subject.accuracy * 100)}%
                  </p>
                </div>
                <div className="mt-5 h-2 overflow-hidden rounded-full bg-midnight-900/8">
                  <div
                    className="h-full rounded-full bg-brand-blue"
                    style={{ width: `${Math.min(100, subject.accuracy * 100)}%` }}
                  />
                </div>
              </Card>
            ))
          )}
        </div>
      </section>

      {selectedTest && (
        <TestDetailModal test={selectedTest} studentId={studentId} onClose={() => setSelectedTest(null)} />
      )}
    </div>
  );
}

function SectionHeading({
  title,
  subtitle,
}: {
  title: string;
  subtitle: string;
}) {
  return (
    <div className="mb-3">
      <h2 className="text-lg font-semibold text-midnight-950 sm:text-xl">{title}</h2>
      <p className="mt-0.5 text-sm text-midnight-700/60">{subtitle}</p>
    </div>
  );
}

function MetricCard({ label, value }: { label: string; value: string }) {
  return (
    <Card className="p-4 sm:p-5">
      <p className="text-xs font-medium leading-5 text-midnight-700/65 sm:text-sm">{label}</p>
      <p className="mt-3 text-2xl font-semibold tabular-nums text-midnight-950 sm:text-3xl">
        {value}
      </p>
    </Card>
  );
}

function TestTypeCard({
  type,
  tests,
}: {
  type: "adaptive" | "topic_wise" | "full_cbt";
  tests: TestSession[];
}) {
  const matching = tests.filter((test) => test.test_type === type);
  const average = matching.length
    ? matching.reduce((sum, test) => sum + test.score_percent, 0) / matching.length
    : null;

  return (
    <Card className="p-5">
      <p className="text-sm font-semibold text-midnight-950">
        {TEST_TYPE_LABELS[type]}
      </p>
      <p className="mt-3 text-3xl font-semibold tabular-nums text-brand-blue">
        {average === null ? "No data" : `${average.toFixed(1)}%`}
      </p>
      <p className="mt-1 text-xs text-midnight-700/55">
        Average score · {matching.length} completed
      </p>
    </Card>
  );
}

function StatusBadge({ status }: { status: TestSession["status"] }) {
  return (
    <span
      className={`inline-flex rounded-full px-2.5 py-1 text-xs font-semibold ${
        status === "completed"
          ? "bg-signal-correct/10 text-signal-correct"
          : "bg-signal-pending/15 text-amber-700"
      }`}
    >
      {status === "completed" ? "Completed" : "In progress"}
    </span>
  );
}

function EmptyState({ title, body }: { title: string; body: string }) {
  return (
    <div className="rounded-xl border border-dashed border-midnight-900/15 bg-midnight-900/[0.02] px-4 py-8 text-center">
      <p className="text-sm font-semibold text-midnight-950">{title}</p>
      <p className="mx-auto mt-1 max-w-sm text-xs leading-5 text-midnight-700/60">{body}</p>
    </div>
  );
}

function formatDate(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Date unavailable";
  return date.toLocaleDateString(undefined, {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

function TestDetailModal({
  test,
  studentId,
  onClose,
}: {
  test: TestSession;
  studentId: string;
  onClose: () => void;
}) {
  const [reviewLoading, setReviewLoading] = useState(test.status === "completed");
  const [reviewError, setReviewError] = useState("");
  const [review, setReview] = useState<PaperReviewOut | null>(null);

  useEffect(() => {
    if (test.status !== "completed") {
      setReviewLoading(false);
      return;
    }
    let cancelled = false;
    setReviewLoading(true);
    setReviewError("");
    api.getPaperReview(studentId, test.paper_number)
      .then((data) => {
        if (cancelled) return;
        setReview(data);
      })
      .catch((err) => {
        if (cancelled) return;
        setReviewError(
          err instanceof ApiError
            ? err.message
            : "Could not load question-wise review.",
        );
      })
      .finally(() => {
        if (!cancelled) setReviewLoading(false);
      });
    return () => { cancelled = true; };
  }, [test, studentId]);

  return (
    <div className="fixed inset-0 z-[120] grid place-items-center bg-slate-950/55 p-4">
      <Card
        role="dialog"
        aria-modal="true"
        className="max-h-[85vh] w-full max-w-2xl overflow-y-auto p-6 shadow-2xl"
      >
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-brand-blue">
              {TEST_TYPE_LABELS[test.test_type]}
            </p>
            <h2 className="mt-1 text-xl font-semibold text-midnight-950">{test.test_name}</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-midnight-900/10 px-3 py-2 text-xs font-semibold text-midnight-700"
          >
            Close
          </button>
        </div>

        <div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <MetricCard label="Score" value={`${test.score_percent.toFixed(1)}%`} />
          <MetricCard label="Correct" value={test.correct_count.toString()} />
          <MetricCard label="Incorrect" value={test.incorrect_count.toString()} />
          <MetricCard label="Unattempted" value={test.unattempted_count.toString()} />
        </div>

        <div className="mt-5">
          {test.status !== "completed" ? (
            <EmptyState
              title="Test is in progress"
              body="Detailed question review becomes available after test submission."
            />
          ) : reviewLoading ? (
            <p className="text-sm text-midnight-700/60">Loading test details...</p>
          ) : reviewError ? (
            <EmptyState title="Question-wise review unavailable" body={reviewError} />
          ) : review ? (
            <div className="space-y-3">
              <SectionHeading
                title="Question-wise review"
                subtitle={`${review.correct_count} correct out of ${review.total_questions} attempted questions`}
              />
              {review.questions.map((question, index) => (
                <Card key={question.question_id} className="p-4">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <p className="text-xs font-medium text-midnight-700/55">
                        Question {index + 1} · {question.topic_id}
                      </p>
                      <p className="mt-2 text-sm leading-6 text-midnight-900">{question.text}</p>
                    </div>
                    <span
                      className={`inline-flex shrink-0 rounded-full px-2.5 py-1 text-xs font-semibold ${
                        question.is_correct
                          ? "bg-signal-correct/10 text-signal-correct"
                          : "bg-signal-incorrect/10 text-signal-incorrect"
                      }`}
                    >
                      {question.is_correct ? "Correct" : "Incorrect"}
                    </span>
                  </div>
                </Card>
              ))}
            </div>
          ) : null}
        </div>
      </Card>
    </div>
  );
}
