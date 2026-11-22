
import { useState } from "react";
import type { FormEvent } from "react";
import { login, signup } from "../../lib/authApi";
import { saveSession } from "../../lib/session";
import type { Student } from "../../types/auth";
import klassedLogo from "../../../klassed-logo.png";

interface AuthPageProps {
  onAuthenticated: (student: Student) => void;
}

type Mode = "signup" | "login";

export function AuthPage({ onAuthenticated }: AuthPageProps) {
  const [mode, setMode] = useState<Mode>("signup");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);
    setSubmitting(true);

    try {
      const student =
        mode === "signup"
          ? await signup({ name, email, password })
          : await login({ email, password });

      saveSession(student);
      onAuthenticated(student);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Something went wrong"
      );
    } finally {
      setSubmitting(false);
    }
  }

  function changeMode(nextMode: Mode) {
    setMode(nextMode);
    setError(null);
    setPassword("");
  }

  return (
    <main className="min-h-screen bg-[#F3F6F8] lg:grid lg:grid-cols-[1.05fr_0.95fr]">

      {/* LEFT BRANDING PANEL */}
      <section className="relative hidden min-h-screen overflow-hidden bg-[#102F46] px-12 py-10 lg:flex lg:flex-col lg:justify-between xl:px-20">

        {/* Background decoration */}
        <div className="pointer-events-none absolute -right-40 -top-40 h-[520px] w-[520px] rounded-full border border-white/[0.07]" />
        <div className="pointer-events-none absolute -right-24 -top-24 h-[360px] w-[360px] rounded-full border border-white/[0.08]" />
        <div className="pointer-events-none absolute -bottom-48 -left-32 h-[480px] w-[480px] rounded-full bg-[#1472A5]/15 blur-3xl" />

        {/* Logo */}
        <div className="relative z-10">
          <img
            src={klassedLogo}
            alt="Klassed"
            className="h-14 w-auto max-w-[230px] object-contain object-left"
          />
        </div>

        {/* Main brand content */}
        <div className="relative z-10 max-w-xl py-16">
          <div className="mb-7 inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/[0.07] px-4 py-2">
            <span className="h-2 w-2 rounded-full bg-[#82A044]" />
            <span className="text-xs font-medium tracking-wide text-slate-200">
              YOUR PERSONAL NEET LEARNING COMPANION
            </span>
          </div>

          <h1 className="text-4xl font-bold leading-[1.2] tracking-tight text-white xl:text-5xl">
            Prepare smarter.
            <br />
            <span className="text-[#82A044]">Perform better.</span>
          </h1>

          <p className="mt-6 max-w-md text-base leading-8 text-slate-300">
            Your NEET preparation, designed around your progress.
            Practice, understand your performance and build stronger
            concepts with adaptive learning.
          </p>

          {/* Feature highlights */}
          <div className="mt-10 grid gap-4 sm:grid-cols-2">

            <div className="flex items-start gap-3 rounded-xl border border-white/10 bg-white/[0.05] p-4">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-[#1472A5]/25 text-[#76C2E8]">
                <svg viewBox="0 0 24 24" fill="none" className="h-5 w-5" stroke="currentColor" strokeWidth="1.8">
                  <path d="M4 19V5m0 14h16M8 15l3-4 3 2 5-7" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </div>
              <div>
                <p className="text-sm font-semibold text-white">
                  Track your progress
                </p>
                <p className="mt-1 text-xs leading-5 text-slate-400">
                  Understand your performance and improvement.
                </p>
              </div>
            </div>

            <div className="flex items-start gap-3 rounded-xl border border-white/10 bg-white/[0.05] p-4">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-[#82A044]/20 text-[#A9C56C]">
                <svg viewBox="0 0 24 24" fill="none" className="h-5 w-5" stroke="currentColor" strokeWidth="1.8">
                  <path d="M12 3v18M5 7h14M7 7l-3 6h6L7 7Zm10 0-3 6h6l-3-6Z" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </div>
              <div>
                <p className="text-sm font-semibold text-white">
                  Adaptive practice
                </p>
                <p className="mt-1 text-xs leading-5 text-slate-400">
                  Practice according to your learning progress.
                </p>
              </div>
            </div>

          </div>
        </div>

        {/* Bottom branding */}
        <div className="relative z-10 flex items-center justify-between border-t border-white/10 pt-6">
          <p className="text-xs text-slate-400">
            Built for focused NEET preparation.
          </p>
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-[#1472A5]" />
            <span className="h-2 w-2 rounded-full bg-[#82A044]" />
            <span className="h-2 w-2 rounded-full bg-[#EF5030]" />
          </div>
        </div>
      </section>

      {/* RIGHT AUTH PANEL */}
      <section className="flex min-h-screen items-center justify-center px-5 py-10 sm:px-8">

        <div className="w-full max-w-[440px]">

          {/* Mobile logo */}
          <div className="mb-9 flex flex-col items-center lg:hidden">
            <img
              src={klassedLogo}
              alt="Klassed"
              className="h-12 max-w-[210px] object-contain"
            />
            <p className="mt-3 text-sm text-slate-500">
              Your personal NEET learning companion
            </p>
          </div>

          {/* Heading */}
          <div className="mb-8">
            <div className="mb-4 hidden h-1 w-12 rounded-full bg-[#82A044] lg:block" />

            <p className="mb-2 text-xs font-bold uppercase tracking-[0.18em] text-[#1472A5]">
              KL ASSED · NEET ADAPTIVE ENGINE
            </p>

            <h2 className="text-3xl font-bold tracking-tight text-[#102F46]">
              {mode === "signup" ? "Create your account" : "Welcome back"}
            </h2>

            <p className="mt-2 text-sm leading-6 text-slate-500">
              {mode === "signup"
                ? "Start your personalised NEET preparation journey."
                : "Log in to continue your NEET preparation."}
            </p>
          </div>

          {/* Auth Card */}
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-[0_12px_45px_rgba(16,47,70,0.07)] sm:p-8">

            {/* Mode toggle */}
            <div className="mb-7 grid grid-cols-2 rounded-xl bg-[#F1F5F7] p-1">
              <button
                type="button"
                onClick={() => changeMode("signup")}
                className={`rounded-lg px-3 py-3 text-sm font-semibold transition-all duration-200 ${
                  mode === "signup"
                    ? "bg-[#1472A5] text-white shadow-sm"
                    : "text-slate-500 hover:text-[#102F46]"
                }`}
              >
                Create account
              </button>

              <button
                type="button"
                onClick={() => changeMode("login")}
                className={`rounded-lg px-3 py-3 text-sm font-semibold transition-all duration-200 ${
                  mode === "login"
                    ? "bg-[#1472A5] text-white shadow-sm"
                    : "text-slate-500 hover:text-[#102F46]"
                }`}
              >
                Log in
              </button>
            </div>

            <form onSubmit={handleSubmit} className="space-y-5">

              {/* Name */}
              {mode === "signup" && (
                <div>
                  <label
                    htmlFor="auth-name"
                    className="mb-2 block text-sm font-semibold text-[#102F46]"
                  >
                    Full name
                  </label>

                  <input
                    id="auth-name"
                    type="text"
                    required
                    autoComplete="name"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    className="w-full rounded-xl border border-slate-200 bg-[#FAFCFD] px-4 py-3.5 text-sm text-[#102F46] outline-none transition placeholder:text-slate-400 hover:border-slate-300 focus:border-[#1472A5] focus:bg-white focus:ring-4 focus:ring-[#1472A5]/10"
                    placeholder="Enter your full name"
                  />
                </div>
              )}

              {/* Email */}
              <div>
                <label
                  htmlFor="auth-email"
                  className="mb-2 block text-sm font-semibold text-[#102F46]"
                >
                  Email address
                </label>

                <div className="relative">
                  <span className="pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-slate-400">
                    <svg viewBox="0 0 24 24" fill="none" className="h-5 w-5" stroke="currentColor" strokeWidth="1.7">
                      <rect x="3" y="5" width="18" height="14" rx="2" />
                      <path d="m4 7 8 6 8-6" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  </span>

                  <input
                    id="auth-email"
                    type="email"
                    required
                    autoComplete="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    className="w-full rounded-xl border border-slate-200 bg-[#FAFCFD] py-3.5 pl-12 pr-4 text-sm text-[#102F46] outline-none transition placeholder:text-slate-400 hover:border-slate-300 focus:border-[#1472A5] focus:bg-white focus:ring-4 focus:ring-[#1472A5]/10"
                    placeholder="you@example.com"
                  />
                </div>
              </div>

              {/* Password */}
              <div>
                <label
                  htmlFor="auth-password"
                  className="mb-2 block text-sm font-semibold text-[#102F46]"
                >
                  Password
                </label>

                <div className="relative">
                  <span className="pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-slate-400">
                    <svg viewBox="0 0 24 24" fill="none" className="h-5 w-5" stroke="currentColor" strokeWidth="1.7">
                      <rect x="4" y="10" width="16" height="11" rx="2" />
                      <path d="M8 10V7a4 4 0 0 1 8 0v3" strokeLinecap="round" />
                    </svg>
                  </span>

                  <input
                    id="auth-password"
                    type={showPassword ? "text" : "password"}
                    required
                    minLength={8}
                    autoComplete={
                      mode === "signup" ? "new-password" : "current-password"
                    }
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    className="w-full rounded-xl border border-slate-200 bg-[#FAFCFD] py-3.5 pl-12 pr-12 text-sm text-[#102F46] outline-none transition placeholder:text-slate-400 hover:border-slate-300 focus:border-[#1472A5] focus:bg-white focus:ring-4 focus:ring-[#1472A5]/10"
                    placeholder="Enter your password"
                  />

                  <button
                    type="button"
                    onClick={() => setShowPassword((value) => !value)}
                    aria-label={showPassword ? "Hide password" : "Show password"}
                    className="absolute right-4 top-1/2 -translate-y-1/2 text-slate-400 transition hover:text-[#1472A5]"
                  >
                    {showPassword ? (
                      <svg viewBox="0 0 24 24" fill="none" className="h-5 w-5" stroke="currentColor" strokeWidth="1.7">
                        <path d="M3 3l18 18M10.6 10.6a2 2 0 0 0 2.8 2.8" strokeLinecap="round" />
                        <path d="M9.9 5.2A10.8 10.8 0 0 1 12 5c5.5 0 9 7 9 7a15 15 0 0 1-3.2 4.1M6.2 6.2C4.1 7.6 3 12 3 12s3.5 7 9 7c1 0 1.9-.2 2.8-.5" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    ) : (
                      <svg viewBox="0 0 24 24" fill="none" className="h-5 w-5" stroke="currentColor" strokeWidth="1.7">
                        <path d="M3 12s3.5-7 9-7 9 7 9 7-3.5 7-9 7-9-7-9-7Z" />
                        <circle cx="12" cy="12" r="3" />
                      </svg>
                    )}
                  </button>
                </div>

                {mode === "signup" && (
                  <p className="mt-2 text-xs text-slate-400">
                    Use at least 8 characters.
                  </p>
                )}
              </div>

              {/* Error */}
              {error && (
                <div
                  role="alert"
                  className="flex items-start gap-2 rounded-xl border border-red-100 bg-red-50 px-4 py-3 text-sm text-red-600"
                >
                  <svg viewBox="0 0 24 24" fill="none" className="mt-0.5 h-4 w-4 shrink-0" stroke="currentColor" strokeWidth="2">
                    <circle cx="12" cy="12" r="9" />
                    <path d="M12 8v5m0 3h.01" strokeLinecap="round" />
                  </svg>
                  <span>{error}</span>
                </div>
              )}

              {/* Submit */}
              <button
                type="submit"
                disabled={submitting}
                className="group flex w-full items-center justify-center gap-2 rounded-xl bg-[#1472A5] px-5 py-4 text-sm font-bold text-white shadow-[0_5px_15px_rgba(20,114,165,0.2)] transition-all duration-200 hover:-translate-y-0.5 hover:bg-[#105E89] hover:shadow-[0_8px_20px_rgba(20,114,165,0.25)] disabled:cursor-not-allowed disabled:opacity-60 disabled:hover:translate-y-0"
              >
                {submitting ? (
                  <>
                    <svg className="h-5 w-5 animate-spin" viewBox="0 0 24 24" fill="none">
                      <circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="3" opacity=".25" />
                      <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
                    </svg>
                    {mode === "signup" ? "Creating account..." : "Logging in..."}
                  </>
                ) : (
                  <>
                    {mode === "signup" ? "Create account" : "Log in"}
                    <svg viewBox="0 0 24 24" fill="none" className="h-4 w-4 transition-transform group-hover:translate-x-1" stroke="currentColor" strokeWidth="2">
                      <path d="M5 12h14m-6-6 6 6-6 6" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  </>
                )}
              </button>
            </form>

            {/* Switch mode */}
            <div className="mt-6 border-t border-slate-100 pt-5 text-center">
              <p className="text-sm text-slate-500">
                {mode === "signup"
                  ? "Already have an account?"
                  : "New to Klassed?"}{" "}
                <button
                  type="button"
                  onClick={() =>
                    changeMode(mode === "signup" ? "login" : "signup")
                  }
                  className="font-bold text-[#1472A5] transition hover:text-[#102F46]"
                >
                  {mode === "signup" ? "Log in" : "Create account"}
                </button>
              </p>
            </div>
          </div>

          {/* Footer */}
          <div className="mt-7 text-center">
            <p className="text-xs leading-6 text-slate-400">
              Personalised learning. Meaningful progress.
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              © {new Date().getFullYear()} Klassed. All rights reserved.
            </p>
          </div>
        </div>
      </section>
    </main>
  );
}
