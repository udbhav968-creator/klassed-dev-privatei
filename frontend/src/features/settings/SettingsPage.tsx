import { useEffect, useState } from "react";
import { Card } from "../../components/ui/Card";
import { Button } from "../../components/ui/Button";
import { getLiveCalibration, getModelProvenance } from "../../lib/mlApi";
import type { Student } from "../../types/auth";

export function SettingsPage({
  student,
  onLogout,
}: {
  student: Student;
  onLogout: () => void;
}) {
  const [prov, setProv] = useState<Awaited<ReturnType<typeof getModelProvenance>> | null>(null);
  const [cal, setCal] = useState<Awaited<ReturnType<typeof getLiveCalibration>> | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    Promise.allSettled([getModelProvenance(), getLiveCalibration()]).then(([pRes, cRes]) => {
      if (cancelled) return;
      if (pRes.status === "fulfilled") setProv(pRes.value);
      if (cRes.status === "fulfilled") setCal(cRes.value);
      setLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="space-y-6">
      <section className="rounded-2xl bg-midnight-950 p-6 text-white sm:p-8">
        <p className="text-xs font-semibold uppercase tracking-wider text-white/60">Account &amp; System</p>
        <h1 className="mt-2 text-2xl font-semibold sm:text-3xl">Profile &amp; ML Transparency</h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-white/65">
          Your student profile and the live honest calibration status of the adaptive ML engine.
        </p>
      </section>

      <Card className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-midnight-950">Student Profile</h2>
            <p className="text-xs text-midnight-700/60">Loaded directly from your account record.</p>
          </div>
          <Button variant="secondary" onClick={onLogout}>Switch account / Log out</Button>
        </div>
        <dl className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
            <dt className="text-xs text-midnight-700/60">Name</dt>
            <dd className="mt-1 text-sm font-semibold text-midnight-950">{student.name}</dd>
          </div>
          <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
            <dt className="text-xs text-midnight-700/60">Email</dt>
            <dd className="mt-1 text-sm font-semibold text-midnight-950">{student.email}</dd>
          </div>
          <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
            <dt className="text-xs text-midnight-700/60">Class &amp; Target Year</dt>
            <dd className="mt-1 text-sm font-semibold text-midnight-950">
              {student.class_level ? `Class ${student.class_level}` : "—"} · NEET {student.target_neet_year ?? "—"}
            </dd>
          </div>
          <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
            <dt className="text-xs text-midnight-700/60">Student ID</dt>
            <dd className="mt-1 font-mono text-xs font-semibold text-midnight-950">{student.student_id}</dd>
          </div>
        </dl>
      </Card>

      <Card className="p-6">
        <h2 className="text-lg font-semibold text-midnight-950">Live ML Calibration &amp; Provenance</h2>
        <p className="mt-1 text-xs text-midnight-700/60">
          Every metric below is computed live from database serving logs and provenance checks — no placeholder numbers.
        </p>

        {loading ? (
          <p className="mt-4 text-sm text-midnight-700/60">Loading live ML status…</p>
        ) : (
          <div className="mt-4 space-y-4">
            {cal && (
              <div className="grid gap-3 sm:grid-cols-4">
                <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
                  <p className="text-xs text-midnight-700/60">Served Logs</p>
                  <p className="mt-1 text-xl font-semibold text-midnight-950">{cal.total_serving_logs}</p>
                </div>
                <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
                  <p className="text-xs text-midnight-700/60">Matched Attempts</p>
                  <p className="mt-1 text-xl font-semibold text-midnight-950">{cal.matched_served_attempts}</p>
                </div>
                <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
                  <p className="text-xs text-midnight-700/60">Live Brier Score</p>
                  <p className="mt-1 text-xl font-semibold text-brand-blue">
                    {cal.brier_score !== null ? cal.brier_score.toFixed(4) : "—"}
                  </p>
                </div>
                <div className="rounded-xl border border-midnight-900/[0.08] p-3.5">
                  <p className="text-xs text-midnight-700/60">Live ECE (10-bin)</p>
                  <p className="mt-1 text-xl font-semibold text-brand-blue">
                    {cal.ece_10bin !== null ? cal.ece_10bin.toFixed(4) : "—"}
                  </p>
                </div>
              </div>
            )}

            {prov && (
              <div className="rounded-xl border border-midnight-900/[0.08] bg-midnight-900/[0.02] p-4 text-xs text-midnight-950">
                <p className="font-semibold">
                  Tracked Models: {prov.models.length} · Provenance Audit: {prov.passed ? "PASSED" : "ATTENTION NEEDED"}
                </p>
                <p className="mt-1 text-midnight-700/75">
                  Offline student-response calibration attempts: {prov.real_student_attempts} ({prov.student_training_status}).
                </p>
              </div>
            )}
          </div>
        )}
      </Card>
    </div>
  );
}
