import { useEffect, useState } from "react";
import { Card } from "../../components/ui/Card";
import { getMlDiagnostics } from "../../lib/mlApi";
import type { MlDiagnostics } from "../../types/ml";

export function StudyPlanPanel({
  studentId,
  refreshKey = 0,
  onPracticeTopic,
}: {
  studentId: string;
  refreshKey?: number;
  onPracticeTopic?: (topicId: string) => void;
}) {
  const [data, setData] = useState<MlDiagnostics | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError("");
    getMlDiagnostics(studentId, 8)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Could not load AI study plan.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [studentId, refreshKey]);

  if (loading) {
    return (
      <Card className="p-5">
        <p className="text-sm text-midnight-700/60">Building your personalized AI study plan and cognitive profile…</p>
      </Card>
    );
  }

  if (error || !data) {
    return (
      <Card className="border-signal-incorrect/20 p-5">
        <p className="text-sm font-semibold text-midnight-950">AI Study Plan unavailable</p>
        <p className="mt-1 text-xs text-midnight-700/60">{error || "Complete a practice paper first."}</p>
      </Card>
    );
  }

  const cov = data.study_plan.syllabus_coverage;
  const skip = data.study_plan.optimal_skip_policy;
  const actions = data.study_plan.improvement_action_table ?? [];
  const skills = data.dina_cognitive_profile.skills ?? [];
  const qTypes = Object.entries(data.attempt_telemetry?.by_question_type ?? {});
  const beh = data.attempt_telemetry?.behavioral_psychometrics;

  return (
    <div className="space-y-6">
      <Card className="flex flex-col gap-5 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-semibold text-midnight-950">Personalized AI Study Plan</h2>
            <p className="text-xs text-midnight-700/60">
              Ranked by NEET chapter weightage, prerequisite blockers, forgetting decay, and expected marks gain.
            </p>
          </div>
          <span className="rounded-full bg-signal-pending/15 px-2.5 py-1 text-xs font-semibold text-amber-700">
            IRT θ {data.irt_profile.theta >= 0 ? `+${data.irt_profile.theta.toFixed(2)}` : data.irt_profile.theta.toFixed(2)} ± {data.irt_profile.theta_sem.toFixed(2)}
          </span>
        </div>

        {cov && (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
              <p className="text-xs text-midnight-700/60">Syllabus Coverage</p>
              <p className="mt-1 text-2xl font-semibold text-brand-blue">{cov.coverage_percent}%</p>
              <p className="text-[11px] text-midnight-700/60">{cov.practiced_chapters} / {cov.total_chapters} chapters</p>
            </div>
            <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
              <p className="text-xs text-midnight-700/60">Mastered / Needs Work</p>
              <p className="mt-1 text-2xl font-semibold text-midnight-950">
                {cov.mastered_chapters} / {cov.less_learned_chapters}
              </p>
              <p className="text-[11px] text-midnight-700/60">{cov.retention_decay_alerts} retention alerts</p>
            </div>
            {skip && (
              <>
                <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
                  <p className="text-xs text-midnight-700/60">NEET +4/−1 Target Attempts</p>
                  <p className="mt-1 text-2xl font-semibold text-midnight-950">
                    {skip.recommended_attempt_questions_per_180} / 180
                  </p>
                  <p className="text-[11px] text-midnight-700/60">Skip ~{skip.recommended_skip_questions_per_180} low-prob items</p>
                </div>
                <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
                  <p className="text-xs text-midnight-700/60">Est. Marks Saved by Skipping</p>
                  <p className="mt-1 text-2xl font-semibold text-signal-correct">+{skip.expected_marks_gained_by_skipping}</p>
                  <p className="text-[11px] text-midnight-700/60">Indicative EV rule (P &lt; 20%)</p>
                </div>
              </>
            )}
          </div>
        )}

        {actions.length > 0 && (
          <div className="overflow-x-auto">
            <p className="mb-2 text-sm font-semibold text-midnight-950">Top Chapters to Practice Next</p>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="text-midnight-700/60">
                  <th className="pb-1.5 pr-3 font-medium">#</th>
                  <th className="pb-1.5 pr-3 font-medium">Chapter</th>
                  <th className="pb-1.5 pr-3 font-medium">Mastery</th>
                  <th className="pb-1.5 pr-3 font-medium">Start Tier</th>
                  <th className="pb-1.5 pr-3 font-medium">Est. Gain</th>
                  <th className="pb-1.5 pr-3 font-medium">Guidance</th>
                  {onPracticeTopic && <th className="pb-1.5 text-right font-medium">Action</th>}
                </tr>
              </thead>
              <tbody>
                {actions.slice(0, 6).map((act) => (
                  <tr key={`${act.rank}-${act.topic_id}`} className="border-t border-midnight-900/[0.06]">
                    <td className="py-2.5 pr-3 font-semibold text-midnight-700/60">{act.rank}</td>
                    <td className="py-2.5 pr-3 font-semibold text-midnight-950">
                      {act.topic_id}
                      <span className="ml-1.5 font-normal text-midnight-700/60">{act.subject}</span>
                    </td>
                    <td className="py-2.5 pr-3 text-midnight-950">{Math.round(act.decayed_mastery_percent)}%</td>
                    <td className="py-2.5 pr-3 capitalize text-midnight-700">{act.recommended_start_tier}</td>
                    <td className="py-2.5 pr-3 font-semibold text-brand-blue">+{act.expected_marks_gain_720.toFixed(1)}</td>
                    <td className="max-w-xs py-2.5 pr-3 text-midnight-700/80">{act.what_to_improve}</td>
                    {onPracticeTopic && (
                      <td className="py-2.5 text-right">
                        <button
                          type="button"
                          onClick={() => onPracticeTopic(act.topic_id === "Thermodynamics" && act.subject ? `${act.topic_id} (${act.subject})` : act.topic_id)}
                          className="rounded-lg border border-brand-blue/30 bg-brand-blue/5 px-2.5 py-1 text-xs font-semibold text-brand-blue transition hover:bg-brand-blue hover:text-white"
                        >
                          Practice →
                        </button>
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {skills.length > 0 && (
        <Card className="p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-midnight-950">8-Skill Cognitive Diagnosis (DINA)</h3>
              <p className="text-xs text-midnight-700/60">
                Heuristic Q-matrix prior (not yet validated on real student cohorts) — updates as you solve more questions.
              </p>
            </div>
          </div>
          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            {skills.map((sk) => {
              const pct = Math.round(sk.mastery_probability * 100);
              return (
                <div key={sk.skill_id} className="rounded-xl border border-midnight-900/[0.08] p-3.5">
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-xs font-semibold text-midnight-950">{sk.name}</p>
                    <span className="text-xs font-semibold text-brand-blue">{pct}%</span>
                  </div>
                  <div className="mt-2 h-2 overflow-hidden rounded-full bg-midnight-900/8">
                    <div
                      className={`h-full rounded-full ${sk.status === "bottleneck" ? "bg-signal-incorrect" : "bg-brand-blue"}`}
                      style={{ width: `${Math.max(4, Math.min(100, pct))}%` }}
                    />
                  </div>
                  <p className="mt-1.5 text-[11px] text-midnight-700/60">
                    {sk.attempts_count > 0 ? `${sk.correct_count}/${sk.attempts_count} observed` : "Prior estimate (no attempts yet)"}
                  </p>
                </div>
              );
            })}
          </div>
        </Card>
      )}

      {(qTypes.length > 0 || (beh && beh.insights.length > 0)) && (
        <Card className="space-y-4 p-5">
          <h3 className="text-base font-semibold text-midnight-950">Numerical vs Conceptual &amp; Speed-Accuracy Profile</h3>
          {beh && beh.insights.length > 0 && (
            <ul className="list-disc space-y-1 rounded-xl border border-brand-blue/20 bg-brand-blue/5 p-3 pl-7 text-xs text-midnight-950">
              {beh.insights.map((line, idx) => (
                <li key={idx}>{line}</li>
              ))}
            </ul>
          )}
          {qTypes.length > 0 && (
            <div className="grid gap-3 sm:grid-cols-3">
              {qTypes.map(([type, st]) => (
                <div key={type} className="rounded-xl border border-midnight-900/[0.08] p-3">
                  <p className="text-xs font-semibold text-midnight-950">{type}</p>
                  <p className="mt-1 text-lg font-semibold text-brand-blue">
                    {st.accuracy !== null ? `${Math.round(st.accuracy * 100)}%` : "—"}
                  </p>
                  <p className="text-[11px] text-midnight-700/60">
                    {st.attempted} attempted · {st.skipped} skipped · {st.avg_time_sec}s avg
                  </p>
                </div>
              ))}
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
