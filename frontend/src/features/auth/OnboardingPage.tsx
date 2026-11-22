
import { useState } from "react";
import { completeOnboarding } from "../../lib/authApi";
import { saveSession } from "../../lib/session";
import type { ClassLevel, Student } from "../../types/auth";

interface OnboardingPageProps {
  student: Student;
  onComplete: (student: Student) => void;
}

const CLASS_OPTIONS: { value: ClassLevel; label: string; description: string }[] = [
  {
    value: "11",
    label: "Class 11",
    description: "Building my foundation",
  },
  {
    value: "12",
    label: "Class 12",
    description: "Preparing alongside boards",
  },
  {
    value: "dropper",
    label: "Dropper",
    description: "Focused NEET preparation",
  },
];

const CURRENT_YEAR = new Date().getFullYear();
const YEAR_OPTIONS = Array.from({ length: 4 }, (_, i) => CURRENT_YEAR + i);

export function OnboardingPage({ student, onComplete }: OnboardingPageProps) {
  const [classLevel, setClassLevel] = useState<ClassLevel | null>(null);
  const [targetYear, setTargetYear] = useState<number>(CURRENT_YEAR + 1);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const firstName = student.name.trim().split(/\s+/)[0] || "Student";

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();

    if (!classLevel) {
      setError("Please select your current class to continue.");
      return;
    }

    setError(null);
    setSubmitting(true);

    try {
      const updated = await completeOnboarding(student.student_id, {
        class_level: classLevel,
        target_neet_year: targetYear,
      });

      saveSession(updated);
      onComplete(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="min-h-screen bg-[#F3F6F8] lg:grid lg:grid-cols-[0.9fr_1.1fr]">

      {/* LEFT: KL ASSED BRANDING PANEL */}
      <section className="relative flex min-h-[260px] flex-col justify-between overflow-hidden bg-[#102F46] px-7 py-8 text-white sm:px-12 sm:py-10 lg:min-h-screen lg:px-16 lg:py-12">

        {/* Decorative circles */}
        <div className="pointer-events-none absolute -right-32 -top-32 h-96 w-96 rounded-full border border-white/[0.07]" />
        <div className="pointer-events-none absolute -right-16 -top-16 h-64 w-64 rounded-full border border-white/[0.07]" />

        {/* Logo */}
        <div className="relative z-10">
          <img
            src="/klassed-logo.png"
            alt="Klassed"
            className="h-10 w-auto object-contain object-left sm:h-12"
          />
        </div>

        {/* Main branding content */}
        <div className="relative z-10 mt-12 max-w-xl lg:mt-0">
          <div className="mb-7 inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/[0.07] px-4 py-2">
            <span className="h-2 w-2 rounded-full bg-[#82A044]" />
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-200">
              Your NEET journey starts here
            </span>
          </div>

          <h1 className="text-4xl font-bold leading-[1.12] tracking-tight sm:text-5xl lg:text-6xl">
            Learning that
            <br />
            adapts to <span className="text-[#82A044]">you.</span>
          </h1>

          <p className="mt-6 max-w-md text-sm leading-7 text-slate-300 sm:text-base">
            A more personalised approach to NEET preparation.
            Understand your progress, practice with purpose and
            build stronger concepts at your own pace.
          </p>

          <div className="mt-8 grid max-w-lg grid-cols-2 gap-3">
            <div className="rounded-xl border border-white/10 bg-white/[0.06] p-4">
              <div className="mb-2 flex h-9 w-9 items-center justify-center rounded-lg bg-[#1472A5]/30 text-[#64B9E0]">
                <svg viewBox="0 0 24 24" fill="none" className="h-5 w-5" stroke="currentColor" strokeWidth="1.8">
                  <path d="M4 19V5m0 14h16M7 15l4-4 3 2 5-6" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </div>
              <p className="text-sm font-semibold">Track progress</p>
              <p className="mt-1 text-xs leading-5 text-slate-400">
                Understand your performance.
              </p>
            </div>

            <div className="rounded-xl border border-white/10 bg-white/[0.06] p-4">
              <div className="mb-2 flex h-9 w-9 items-center justify-center rounded-lg bg-[#82A044]/20 text-[#A9C66F]">
                <svg viewBox="0 0 24 24" fill="none" className="h-5 w-5" stroke="currentColor" strokeWidth="1.8">
                  <path d="M12 3v18m-7-14h14M7 7l-3 7h6L7 7Zm10 0-3 7h6l-3-7Z" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </div>
              <p className="text-sm font-semibold">Adaptive practice</p>
              <p className="mt-1 text-xs leading-5 text-slate-400">
                Practice according to your progress.
              </p>
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="relative z-10 mt-10 hidden border-t border-white/10 pt-6 lg:block">
          <p className="text-xs text-slate-400">
            Built for focused NEET preparation.
          </p>
        </div>
      </section>

      {/* RIGHT: ONBOARDING FORM */}
      <section className="flex min-h-[600px] items-center justify-center px-5 py-12 sm:px-10 lg:min-h-screen lg:px-12">
        <div className="w-full max-w-xl">

          {/* Heading */}
          <div className="mb-8">
            <div className="mb-4 h-1 w-12 rounded-full bg-[#82A044]" />

            <p className="text-xs font-bold uppercase tracking-[0.2em] text-[#1472A5]">
              KL ASSED · NEET ADAPTIVE ENGINE
            </p>

            <h2 className="mt-3 text-3xl font-bold tracking-tight text-[#102F46] sm:text-4xl">
              Welcome, {firstName}.
            </h2>

            <p className="mt-3 text-sm leading-6 text-slate-500 sm:text-base">
              Let's personalise your NEET preparation.
              Just a couple of details before you get started.
            </p>
          </div>

          {/* Form card */}
          <form
            onSubmit={handleSubmit}
            className="rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_12px_40px_rgba(16,47,70,0.07)] sm:p-8"
          >

            {/* Progress indicator */}
            <div className="mb-7 flex items-center justify-between">
              <div>
                <p className="text-sm font-semibold text-[#102F46]">
                  Your learning profile
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Step 1 of 1 · Quick setup
                </p>
              </div>

              <div className="flex gap-1.5">
                <span className="h-1.5 w-7 rounded-full bg-[#1472A5]" />
                <span className="h-1.5 w-2 rounded-full bg-[#DCE5EA]" />
                <span className="h-1.5 w-2 rounded-full bg-[#DCE5EA]" />
              </div>
            </div>

            {/* Class selection */}
            <div>
              <label className="mb-3 block text-sm font-semibold text-[#102F46]">
                Which class are you currently in?
                <span className="ml-1 text-[#EF5030]">*</span>
              </label>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                {CLASS_OPTIONS.map((option) => {
                  const selected = classLevel === option.value;

                  return (
                    <button
                      key={option.value}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => {
                        setClassLevel(option.value);
                        setError(null);
                      }}
                      className={`relative rounded-xl border p-4 text-left transition-all duration-200 focus:outline-none focus:ring-2 focus:ring-[#1472A5]/30 ${
                        selected
                          ? "border-[#1472A5] bg-[#1472A5]/[0.06] shadow-sm"
                          : "border-slate-200 bg-white hover:border-[#1472A5]/50 hover:bg-slate-50"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className={`text-sm font-bold ${
                          selected ? "text-[#1472A5]" : "text-[#102F46]"
                        }`}>
                          {option.label}
                        </span>

                        <span className={`flex h-5 w-5 items-center justify-center rounded-full border ${
                          selected
                            ? "border-[#1472A5] bg-[#1472A5] text-white"
                            : "border-slate-300 text-transparent"
                        }`}>
                          <svg viewBox="0 0 20 20" fill="none" className="h-3 w-3" stroke="currentColor" strokeWidth="2.5">
                            <path d="m4 10 4 4 8-8" strokeLinecap="round" strokeLinejoin="round" />
                          </svg>
                        </span>
                      </div>

                      <p className="mt-2 text-[11px] leading-4 text-slate-500">
                        {option.description}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Target NEET year */}
            <div className="mt-7">
              <label
                htmlFor="target-neet-year"
                className="mb-2 block text-sm font-semibold text-[#102F46]"
              >
                Target NEET examination year
              </label>

              <div className="relative">
                <select
                  id="target-neet-year"
                  value={targetYear}
                  onChange={(e) => setTargetYear(Number(e.target.value))}
                  className="w-full appearance-none rounded-xl border border-slate-200 bg-[#F8FAFB] px-4 py-3.5 text-sm font-medium text-[#102F46] outline-none transition focus:border-[#1472A5] focus:ring-2 focus:ring-[#1472A5]/10"
                >
                  {YEAR_OPTIONS.map((year) => (
                    <option key={year} value={year}>
                      NEET {year}
                    </option>
                  ))}
                </select>

                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  className="pointer-events-none absolute right-4 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <path d="m6 9 6 6 6-6" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </div>
            </div>

            {/* Error */}
            {error && (
              <div
                role="alert"
                className="mt-5 rounded-xl border border-red-100 bg-red-50 px-4 py-3 text-sm text-red-600"
              >
                {error}
              </div>
            )}

            {/* Submit */}
            <button
              type="submit"
              disabled={submitting}
              className="mt-8 flex w-full items-center justify-center gap-2 rounded-xl bg-[#1472A5] px-5 py-4 text-sm font-semibold text-white shadow-[0_6px_16px_rgba(20,114,165,0.20)] transition hover:bg-[#105F8A] focus:outline-none focus:ring-2 focus:ring-[#1472A5]/40 focus:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {submitting ? "Setting up your profile..." : "Start studying"}

              {!submitting && (
                <svg viewBox="0 0 24 24" fill="none" className="h-4 w-4" stroke="currentColor" strokeWidth="2">
                  <path d="M5 12h14m-6-6 6 6-6 6" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              )}
            </button>

            <p className="mt-4 text-center text-[11px] leading-5 text-slate-400">
              Your preparation journey starts with a single step.
            </p>
          </form>

          {/* Footer */}
          <div className="mt-7 text-center">
            <p className="text-xs text-slate-400">
              Personalised learning. Meaningful progress.
            </p>
            <p className="mt-2 text-[11px] text-slate-400">
              © {CURRENT_YEAR} Klassed. All rights reserved.
            </p>
          </div>
        </div>
      </section>
    </main>
  );
}
