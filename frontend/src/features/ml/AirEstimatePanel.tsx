import { useEffect, useState } from "react";
import { Card } from "../../components/ui/Card";
import { getAirEstimate } from "../../lib/mlApi";
import type { AirEstimate, FocusChapter } from "../../types/ml";

// Usage (Dashboard overview tab):  <AirEstimatePanel studentId={studentId} refreshKey={refreshKey} />
// Shows an INDICATIVE rank range. The reliability statement from the backend is always displayed.

const inr = (n: number) => n.toLocaleString("en-IN");

const trendLabel: Record<string, string> = { rising: "Rising in NEET", falling: "Falling in NEET", stable: "Steady" };
const statusStyle: Record<string, string> = {
  SECURE: "bg-signal-correct/10 text-signal-correct",
  COMPETITIVE: "bg-signal-pending/15 text-amber-700",
  REACH: "bg-midnight-900/5 text-midnight-700/60",
  UNLIKELY: "bg-midnight-900/5 text-midnight-700/60",
};

function ChapterRow({
  row,
  onPracticeTopic,
}: {
  row: FocusChapter;
  onPracticeTopic?: (topicId: string) => void;
}) {
  return (
    <tr className="border-t border-midnight-900/[0.06]">
      <td className="py-2 pr-3 text-sm font-medium text-midnight-950">
        {row.chapter}
        <span className="ml-2 text-xs text-midnight-700/60">{row.subject}</span>
      </td>
      <td className="py-2 pr-3 text-sm text-midnight-950">
        {Math.round(row.mastery * 100)}%
        {row.evidence === "prior_only" && <span className="ml-1 text-xs text-midnight-700/60">(not enough answers yet)</span>}
      </td>
      <td className="py-2 pr-3 text-sm text-midnight-950">{row.expected_questions_per_neet_paper.toFixed(1)}</td>
      <td className="py-2 pr-3 text-xs text-midnight-700/60">{row.pyq_trend ? trendLabel[row.pyq_trend] : "-"}</td>
      <td className="py-2 pr-3 text-sm font-semibold text-brand-blue">+{row.marks_at_stake_if_target_reached.toFixed(1)} marks</td>
      {onPracticeTopic && (
        <td className="py-2 text-right">
          <button
            type="button"
            onClick={() => onPracticeTopic(row.chapter === "Thermodynamics" && row.subject ? `${row.chapter} (${row.subject})` : row.chapter)}
            className="rounded-lg border border-brand-blue/30 bg-brand-blue/5 px-2.5 py-1 text-xs font-semibold text-brand-blue transition hover:bg-brand-blue hover:text-white"
          >
            Practice →
          </button>
        </td>
      )}
    </tr>
  );
}

export function AirEstimatePanel({
  studentId,
  refreshKey = 0,
  paperNumber,
  onPracticeTopic,
}: {
  studentId: string;
  refreshKey?: number;
  paperNumber?: number;
  onPracticeTopic?: (topicId: string) => void;
}) {
  const [data, setData] = useState<AirEstimate | null>(null);
  const [error, setError] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [syllabusMode, setSyllabusMode] = useState<"all" | "nmc_reduced">("all");

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError("");
    getAirEstimate(studentId, { paperNumber, syllabusMode })
      .then((result) => {
        if (!cancelled) setData(result);
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Could not load your estimate.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [studentId, refreshKey, paperNumber, syllabusMode]);

  if (loading) {
    return (
      <Card>
        <p className="text-sm text-midnight-700/60">Estimating your rank...</p>
      </Card>
    );
  }
  if (error) {
    return (
      <Card className="border-signal-incorrect/20">
        <p className="text-sm font-semibold text-midnight-950">Rank estimate unavailable</p>
        <p className="mt-1 text-xs text-midnight-700/60">{error}</p>
      </Card>
    );
  }
  if (!data || data.status === "no_scored_responses") {
    return (
      <Card>
        <p className="text-sm font-semibold text-midnight-950">Rank estimate</p>
        <p className="mt-1 text-xs text-midnight-700/60">Complete the initial assessment or a full-length paper to see your estimated marks and rank.</p>
      </Card>
    );
  }

  const focus = (data.focus_chapters ?? []).filter((c) => c.in_syllabus).slice(0, 5);
  const rangeOnly = data.air?.display.mode === "range_only";
  const rankRange = data.air?.display.rank_range_all_label_assumptions;
  const marksRange = data.air?.display.marks_range_all_label_assumptions;
  const yearScenarios = data.air?.paper_year_scenarios ? Object.entries(data.air.paper_year_scenarios) : [];

  return (
    <Card className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <p className="text-sm font-semibold text-midnight-950">
            {paperNumber ? `Paper ${paperNumber} · Rank estimate` : "Rank estimate"}
          </p>
          <span className="inline-flex items-center rounded-full bg-signal-pending/15 px-2.5 py-1 text-xs font-semibold text-amber-700">Indicative, not a prediction</span>
        </div>
        <div className="inline-flex rounded-full border border-midnight-900/10 bg-midnight-900/[0.03] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setSyllabusMode("all")}
            className={`rounded-full px-2.5 py-1 font-medium transition ${syllabusMode === "all" ? "bg-midnight-950 text-white" : "text-midnight-700/70 hover:text-midnight-950"}`}
          >
            Full NEET
          </button>
          <button
            type="button"
            onClick={() => setSyllabusMode("nmc_reduced")}
            className={`rounded-full px-2.5 py-1 font-medium transition ${syllabusMode === "nmc_reduced" ? "bg-midnight-950 text-white" : "text-midnight-700/70 hover:text-midnight-950"}`}
          >
            NMC Reduced
          </button>
        </div>
      </div>

      {data.air ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {rangeOnly && rankRange ? (
            <div>
              <p className="text-2xl font-semibold text-brand-blue">{inr(rankRange[0])} to {inr(rankRange[1])}</p>
              <p className="text-xs text-midnight-700/60">estimated All-India Rank range (low confidence)</p>
            </div>
          ) : (
            <div>
              <p className="text-3xl font-semibold text-brand-blue">about {inr(data.air.display.estimate)}</p>
              <p className="text-xs text-midnight-700/60">estimated All-India Rank ({data.air.percentile.toFixed(1)}%ile)</p>
            </div>
          )}
          <div>
            <p className="text-xl font-semibold text-midnight-950">
              {inr(data.air.display.range_90[0])} to {inr(data.air.display.range_90[1])}
            </p>
            <p className="text-xs text-midnight-700/60">likely range (90%)</p>
          </div>
          <div>
            <p className="text-xl font-semibold text-midnight-950">
              {rangeOnly && marksRange
                ? `${Math.round(marksRange[0])} to ${Math.round(marksRange[1])} / 720`
                : data.scores?.equated_neet_marks !== null && data.scores?.equated_neet_marks !== undefined
                  ? `${Math.round(data.scores.equated_neet_marks)} / 720`
                  : "-"}
            </p>
            <p className="text-xs text-midnight-700/60">NEET-scale marks{data.mock_difficulty ? ` (this paper was ${data.mock_difficulty.verdict})` : ""}</p>
          </div>
          <div>
            <p className="text-xl font-semibold text-midnight-950">
              {data.scores?.raw_marks_this_attempt !== undefined ? `${data.scores.raw_marks_this_attempt} marks` : "-"}
            </p>
            <p className="text-xs text-midnight-700/60">raw +4/−1 score this attempt</p>
          </div>
        </div>
      ) : (
        <div className="space-y-1">
          <p className="text-sm text-midnight-950">{data.reason ?? "Not enough evidence for a rank yet."}</p>
          {data.scores?.raw_marks_this_attempt !== undefined && (
            <p className="text-xs text-midnight-700/60">Raw +4/−1 score this attempt: {data.scores.raw_marks_this_attempt} marks.</p>
          )}
        </div>
      )}

      {data.air && (
        <div className="space-y-2">
          {rangeOnly && data.air.display.mode_reason && (
            <p className="text-xs font-medium text-amber-700">{data.air.display.mode_reason}</p>
          )}
          <p className="text-xs text-midnight-700/60">
            If the difficulty assumptions are off, the range widens to {inr(data.air.display.range_if_assumptions_wrong[0])} to {inr(data.air.display.range_if_assumptions_wrong[1])}.
          </p>
          {yearScenarios.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {yearScenarios.map(([year, sc]) => (
                <span key={year} className="inline-flex items-center rounded-lg border border-midnight-900/10 bg-midnight-900/[0.02] px-2.5 py-1 text-xs text-midnight-950">
                  <span className="font-semibold">NEET {year}</span>
                  <span className="mx-1.5 text-midnight-700/40">·</span>
                  <span>~AIR {inr(sc.air)}</span>
                  <span className="ml-1.5 text-midnight-700/60">(cut-off {sc.general_cutoff})</span>
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {data.reliability && (
        <div className="rounded-lg border border-signal-pending/40 bg-signal-pending/10 p-3 text-xs text-midnight-950">{data.reliability.statement}</div>
      )}

      {data.college_reach && data.college_reach.length > 0 && (
        <div>
          <p className="mb-2 text-sm font-semibold text-midnight-950">College reach (approximate)</p>
          <div className="flex flex-wrap gap-2">
            {data.college_reach.slice(0, 4).map((c) => (
              <span key={c.college_tier} className={`inline-flex items-center rounded-full px-2.5 py-1 text-xs font-medium ${statusStyle[c.status] ?? statusStyle.REACH}`}>
                {c.college_tier}: {c.status.toLowerCase()} ({Math.round(c.probability_percent)}%)
              </span>
            ))}
          </div>
        </div>
      )}

      {focus.length > 0 && (
        <div className="overflow-x-auto">
          <p className="mb-2 text-sm font-semibold text-midnight-950">What to study first</p>
          <table className="w-full text-left">
            <thead>
              <tr className="text-xs text-midnight-700/60">
                <th className="pb-1 pr-3 font-medium">Chapter</th>
                <th className="pb-1 pr-3 font-medium">Mastery</th>
                <th className="pb-1 pr-3 font-medium">Questions per paper</th>
                <th className="pb-1 pr-3 font-medium">Trend</th>
                <th className="pb-1 pr-3 font-medium">If you reach 85%</th>
                {onPracticeTopic && <th className="pb-1 text-right font-medium">Action</th>}
              </tr>
            </thead>
            <tbody>
              {focus.map((row) => (
                <ChapterRow key={`${row.subject}-${row.chapter}`} row={row} onPracticeTopic={onPracticeTopic} />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}
