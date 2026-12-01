import { useEffect, useState } from "react";
import { Card } from "../../components/ui/Card";
import { getStudentTelemetry } from "../../lib/mlApi";
import type { StudentTelemetry } from "../../types/ml";

export function ExamTelemetryPanel({
  studentId,
  paperNumber,
}: {
  studentId: string;
  paperNumber?: number;
}) {
  const [data, setData] = useState<StudentTelemetry | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    getStudentTelemetry(studentId, paperNumber)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch(() => {
        if (!cancelled) setData(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [studentId, paperNumber]);

  if (loading || !data || data.overall.total_questions === 0) return null;

  const qTypes = Object.entries(data.by_question_type);
  const weakSubtopics = data.by_subtopic.slice(0, 6);
  const beh = data.behavioral_psychometrics;

  return (
    <Card className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="text-sm font-semibold text-midnight-950">Speed, Question-Type &amp; Behavior Breakdown</p>
          <p className="text-xs text-midnight-700/60">
            Exact time spent, numerical vs conceptual split, revisits, option changes, and skipped items.
          </p>
        </div>
        <span className="rounded-full bg-midnight-900/5 px-2.5 py-1 text-xs font-medium text-midnight-700">
          Avg {data.overall.avg_time_attempted_sec}s / attempted
        </span>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="rounded-xl border border-midnight-900/[0.08] p-3">
          <p className="text-lg font-semibold text-midnight-950">{data.overall.skipped_after_visit}</p>
          <p className="text-xs text-midnight-700/60">Visited &amp; skipped ({data.overall.avg_time_skipped_sec}s avg)</p>
        </div>
        <div className="rounded-xl border border-midnight-900/[0.08] p-3">
          <p className="text-lg font-semibold text-midnight-950">{data.overall.total_revisits}</p>
          <p className="text-xs text-midnight-700/60">Question revisits</p>
        </div>
        <div className="rounded-xl border border-midnight-900/[0.08] p-3">
          <p className="text-lg font-semibold text-midnight-950">{data.overall.total_answer_changes}</p>
          <p className="text-xs text-midnight-700/60">Option changes</p>
        </div>
        <div className="rounded-xl border border-midnight-900/[0.08] p-3">
          <p className="text-lg font-semibold text-midnight-950">{data.overall.marked_for_review_count}</p>
          <p className="text-xs text-midnight-700/60">Marked for review</p>
        </div>
      </div>

      {beh && beh.insights.length > 0 && (
        <div className="rounded-xl border border-brand-blue/20 bg-brand-blue/5 p-3 text-xs text-midnight-950">
          <p className="mb-1.5 font-semibold text-brand-navy">Pacing &amp; Behavior Signals</p>
          <ul className="list-disc space-y-1 pl-4">
            {beh.insights.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
        </div>
      )}

      {qTypes.length > 0 && (
        <div className="overflow-x-auto">
          <p className="mb-2 text-sm font-semibold text-midnight-950">By Question Type (Numerical vs Conceptual)</p>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="text-midnight-700/60">
                <th className="pb-1.5 pr-3 font-medium">Type</th>
                <th className="pb-1.5 pr-3 font-medium">Attempted</th>
                <th className="pb-1.5 pr-3 font-medium">Skipped</th>
                <th className="pb-1.5 pr-3 font-medium">Accuracy</th>
                <th className="pb-1.5 font-medium">Avg time</th>
              </tr>
            </thead>
            <tbody>
              {qTypes.map(([type, stats]) => (
                <tr key={type} className="border-t border-midnight-900/[0.06]">
                  <td className="py-2 pr-3 font-semibold text-midnight-950">{type}</td>
                  <td className="py-2 pr-3 text-midnight-950">{stats.attempted} / {stats.total}</td>
                  <td className="py-2 pr-3 text-midnight-700/70">{stats.skipped}</td>
                  <td className="py-2 pr-3 font-semibold text-brand-blue">
                    {stats.accuracy !== null ? `${Math.round(stats.accuracy * 100)}%` : "—"}
                  </td>
                  <td className="py-2 text-midnight-700/70">{stats.avg_time_sec}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {weakSubtopics.length > 0 && (
        <div className="overflow-x-auto">
          <p className="mb-2 text-sm font-semibold text-midnight-950">Subtopics Needing Attention</p>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="text-midnight-700/60">
                <th className="pb-1.5 pr-3 font-medium">Subtopic</th>
                <th className="pb-1.5 pr-3 font-medium">Chapter</th>
                <th className="pb-1.5 pr-3 font-medium">Accuracy</th>
                <th className="pb-1.5 font-medium">Avg time</th>
              </tr>
            </thead>
            <tbody>
              {weakSubtopics.map((row) => (
                <tr key={`${row.chapter}-${row.subtopic_tag}`} className="border-t border-midnight-900/[0.06]">
                  <td className="py-2 pr-3 font-medium text-midnight-950">{row.subtopic_tag}</td>
                  <td className="py-2 pr-3 text-midnight-700/70">{row.chapter}</td>
                  <td className="py-2 pr-3 font-semibold text-brand-blue">
                    {row.accuracy !== null ? `${Math.round(row.accuracy * 100)}% (${row.correct}/${row.attempted})` : `Skipped (${row.skipped})`}
                  </td>
                  <td className="py-2 text-midnight-700/70">{row.avg_time_sec}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}
