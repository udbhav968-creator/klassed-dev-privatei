import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AirEstimatePanel } from "../AirEstimatePanel";
import { ExamTelemetryPanel } from "../ExamTelemetryPanel";
import { StudyPlanPanel } from "../StudyPlanPanel";
import { SettingsPage } from "../../settings/SettingsPage";
import { AnalyticsPage } from "../../analytics/AnalyticsPage";
import { readExamDraft, saveExamDraft } from "../../adaptive-paper/examSession";
import { authHeaders, clearSession, saveSession } from "../../../lib/session";

const mockFetch = vi.fn();

beforeEach(() => {
  mockFetch.mockReset();
  vi.stubGlobal("fetch", mockFetch);
  sessionStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function jsonResponse(body: unknown, status = 200) {
  return Promise.resolve({
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? "OK" : "Error",
    json: () => Promise.resolve(body),
  });
}

describe("ExamSession draft persistence", () => {
  it("saves and restores behavioral telemetry refs cleanly", () => {
    saveExamDraft("S1", false, {
      submissionId: "sub-1",
      paperNumber: 2,
      source: { kind: "adaptive", length: 30 },
      deadlineAt: Date.now() + 60_000,
      questions: [],
      selectedIndex: 0,
      answers: { 0: 1 },
      visited: [0, 1],
      marked: [1],
      timeByQuestion: { 0: 25000 },
      visitsByQuestion: { 0: 2, 1: 1 },
      answerChangesByQuestion: { 0: 1 },
      submissionRequested: false,
    });
    const restored = readExamDraft("S1", false);
    expect(restored?.visitsByQuestion?.[0]).toBe(2);
    expect(restored?.answerChangesByQuestion?.[0]).toBe(1);
    expect(restored?.source).toEqual({ kind: "adaptive", length: 30 });
    saveExamDraft("S1", false, null);
    expect(readExamDraft("S1", false)).toBeNull();
  });
});

describe("AirEstimatePanel", () => {
  it("renders indicative AIR, toggles NMC Reduced mode, and routes Thermodynamics Practice button with subject", async () => {
    const airPayload = {
      status: "ok",
      air: {
        estimate: 14200,
        range_90: [9000, 22000],
        percentile: 99.3,
        paper_year_scenarios: {
          "2024": { general_cutoff: 164, candidates_appeared: 2333297, score_on_reference_scale: 615, percentile: 99.3, air: 14200 },
          "2025": { general_cutoff: 144, candidates_appeared: 2209318, score_on_reference_scale: 635, percentile: 99.5, air: 10800 },
        },
        range_if_assumptions_wrong: [6000, 34000],
        display: {
          estimate: 14000,
          range_90: [9000, 22000],
          range_if_assumptions_wrong: [6000, 34000],
          note: "rounded",
        },
      },
      scores: { raw_marks_this_attempt: 610, equated_neet_marks: 615, interval_90: [590, 640] },
      mock_difficulty: { verdict: "standard", gap_marks: 2 },
      reliability: { statement: "Indicative range only.", basis: "prior" },
      college_reach: [{ college_tier: "Government MBBS", probability_percent: 78, status: "COMPETITIVE" }],
      focus_chapters: [
        {
          chapter: "Thermodynamics",
          subject: "Physics",
          mastery: 0.35,
          evidence: "measured",
          expected_questions_per_neet_paper: 2.5,
          pyq_trend: "rising",
          marks_at_stake_if_target_reached: 6.2,
          air_places_gained_if_target_reached: 1200,
          in_syllabus: true,
        },
      ],
    };
    mockFetch.mockImplementation(() => jsonResponse(airPayload));
    const onPractice = vi.fn();

    render(<AirEstimatePanel studentId="S1" paperNumber={1} onPracticeTopic={onPractice} />);

    expect(await screen.findByText(/about 14,000/i)).toBeInTheDocument();
    expect(screen.getByText(/Indicative, not a prediction/i)).toBeInTheDocument();
    expect(screen.getByText(/610 marks/i)).toBeInTheDocument();
    expect(screen.getByText(/NEET 2024/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Practice/i }));
    expect(onPractice).toHaveBeenCalledWith("Thermodynamics (Physics)");

    fireEvent.click(screen.getByRole("button", { name: /NMC Reduced/i }));
    await waitFor(() => {
      expect(mockFetch).toHaveBeenLastCalledWith(expect.stringContaining("syllabus_mode=nmc_reduced"), expect.anything());
    });
  });
});

describe("Session access token", () => {
  it("sends the bearer token and keeps it when onboarding returns a row without one", () => {
    clearSession();
    expect(authHeaders()).toEqual({});
    saveSession({ student_id: "S1", name: "A", email: "a@example.com", class_level: null, target_neet_year: null, onboarded: false, access_token: "v1.tok" });
    expect(authHeaders()).toEqual({ Authorization: "Bearer v1.tok" });
    saveSession({ student_id: "S1", name: "A", email: "a@example.com", class_level: "12", target_neet_year: 2027, onboarded: true });
    expect(authHeaders()).toEqual({ Authorization: "Bearer v1.tok" });
    clearSession();
  });
});

describe("AirEstimatePanel low-confidence mode", () => {
  it("shows only the rank range when the difficulty-label assumptions disagree", async () => {
    const airPayload = {
      status: "ok",
      air: {
        estimate: 1727509,
        range_90: [1500000, 1900000],
        percentile: 13.6,
        paper_year_scenarios: {},
        range_if_assumptions_wrong: [400000, 1950000],
        display: {
          estimate: 1700000,
          range_90: [1500000, 1900000],
          range_if_assumptions_wrong: [400000, 1900000],
          note: "rounded",
          mode: "range_only",
          confidence: "low",
          marks_range_all_label_assumptions: [85.4, 237.9],
          rank_range_all_label_assumptions: [910000, 1700000],
          label_spread_marks: 152.5,
          mode_reason: "The difficulty-label assumptions disagree by 152 marks, more than 40, so only the range is shown.",
        },
      },
      scores: { raw_marks_this_attempt: 270, equated_neet_marks: 85.4, interval_90: [60, 110] },
      reliability: { statement: "Indicative range only.", basis: "prior" },
      college_reach: [],
      focus_chapters: [],
    };
    mockFetch.mockImplementation(() => jsonResponse(airPayload));
    render(<AirEstimatePanel studentId="S2" paperNumber={1} />);
    expect(await screen.findByText(/9,10,000 to 17,00,000|910,000 to 1,700,000/)).toBeInTheDocument();
    expect(screen.getByText(/low confidence/i)).toBeInTheDocument();
    expect(screen.getByText(/85 to 238 \/ 720/)).toBeInTheDocument();
    expect(screen.queryByText(/about 17/)).not.toBeInTheDocument();
  });
});

describe("ExamTelemetryPanel", () => {
  it("renders Numerical vs Conceptual breakdown, behavior insights, and weak subtopics", async () => {
    mockFetch.mockImplementation(() =>
      jsonResponse({
        student_id: "S1",
        paper_number: 1,
        overall: {
          total_questions: 10,
          attempted: 8,
          correct: 6,
          incorrect: 2,
          accuracy: 0.75,
          skipped_after_visit: 1,
          not_visited: 1,
          marked_for_review_count: 2,
          total_revisits: 4,
          total_answer_changes: 3,
          total_time_ms: 420000,
          avg_time_attempted_sec: 48.5,
          avg_time_skipped_sec: 32.0,
        },
        behavioral_psychometrics: {
          counts: { fluent_mastery: 5, slow_mastery: 1, conceptual_gap: 1, second_guess_trap: 1, time_sink_struggle: 0, careless_slip_or_rush: 0, rapid_guess: 0, skipped_struggle: 1, skipped_quick: 0, not_visited: 1 },
          rapid_guess_adjustment: { rapid_guess_items_excluded: 0, raw_theta: 0.4, filtered_theta: 0.4, delta_theta: 0 },
          insights: ["Slow mastery on 1 correct question(s) (>=1.6x expected time)."],
          basis: "policy",
        },
        by_question_type: {
          Numerical: { total: 4, attempted: 3, skipped: 1, correct: 2, accuracy: 0.67, avg_time_sec: 65, avg_expected_sec: 60, answer_changes: 2 },
          Conceptual: { total: 6, attempted: 5, skipped: 1, correct: 4, accuracy: 0.8, avg_time_sec: 38, avg_expected_sec: 45, answer_changes: 1 },
        },
        by_subtopic: [
          { chapter: "Electrostatics", subtopic_tag: "Gauss Law", subject: "Physics", total: 2, attempted: 2, skipped: 0, correct: 0, accuracy: 0, avg_time_sec: 72, revisits: 2, answer_changes: 1 },
        ],
        question_log: [],
        retraining_readiness: { db_students_with_attempts: 1, db_total_scored_attempts: 8, irt_bkt_em_min_students: 200, irt_bkt_em_min_attempts: 20000, deep_kt_min_students: 300, ready_for_real_irt_bkt_retrain: false, ready_for_real_deep_kt_retrain: false },
      }),
    );

    render(<ExamTelemetryPanel studentId="S1" paperNumber={1} />);
    expect(await screen.findByText(/By Question Type/i)).toBeInTheDocument();
    expect(screen.getByText("Numerical")).toBeInTheDocument();
    expect(screen.getByText("Conceptual")).toBeInTheDocument();
    expect(screen.getByText("Gauss Law")).toBeInTheDocument();
    expect(screen.getByText(/Slow mastery on 1 correct/i)).toBeInTheDocument();
  });
});

describe("StudyPlanPanel & SettingsPage", () => {
  it("renders StudyPlanPanel syllabus coverage, DINA skills, and routes Thermodynamics Practice", async () => {
    mockFetch.mockImplementation(() =>
      jsonResponse({
        student_id: "S1",
        irt_profile: { theta: 0.25, theta_sem: 0.31, answers_used: 45 },
        topic_progression: [],
        dina_cognitive_profile: {
          skills: [
            { skill_id: "num", name: "Multi-Step Numerical Computation", description: "", mastery_probability: 0.32, posterior_sd: 0.15, attempts_count: 5, correct_count: 1, status: "bottleneck" },
          ],
        },
        study_plan: {
          syllabus_coverage: { total_chapters: 65, practiced_chapters: 12, untouched_chapters: 53, coverage_percent: 18.5, mastered_chapters: 4, less_learned_chapters: 3, retention_decay_alerts: 1 },
          optimal_skip_policy: { recommended_attempt_questions_per_180: 142, recommended_skip_questions_per_180: 38, expected_marks_gained_by_skipping: 14 },
          improvement_action_table: [
            { rank: 1, topic_id: "Thermodynamics", subject: "Chemistry", lesson_status: "LESS_LEARNED", diagnostic_category: "CONCEPT_GAP", current_mastery_percent: 30, decayed_mastery_percent: 28, expected_marks_gain_720: 11.4, blocking_prerequisites: [], recommended_start_tier: "basic", recommended_drill_questions: 10, what_to_improve: "Revise enthalpy & Gibbs energy." },
          ],
        },
      }),
    );
    const onPractice = vi.fn();
    render(<StudyPlanPanel studentId="S1" onPracticeTopic={onPractice} />);
    expect(await screen.findByText(/18\.5%/)).toBeInTheDocument();
    expect(screen.getByText(/Multi-Step Numerical Computation/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Practice/i }));
    expect(onPractice).toHaveBeenCalledWith("Thermodynamics (Chemistry)");
  });

  it("renders SettingsPage with real profile and live ML provenance (no placeholder text)", async () => {
    mockFetch.mockImplementation((url: string) => {
      if (url.includes("model_provenance")) {
        return jsonResponse({ real_student_attempts: 0, student_training_status: "SKIPPED_INSUFFICIENT_DATA", passed: true, models: Array.from({ length: 23 }, (_, i) => ({ id: `m${i}`, name: `M${i}`, basis: "prior", validated_on_real_students: false })) });
      }
      return jsonResponse({ total_serving_logs: 90, total_test_attempts: 90, matched_served_attempts: 90, mean_predicted_p: 0.61, observed_accuracy: 0.64, brier_score: 0.1863, ece_10bin: 0.0311, drift_alert: false });
    });

    render(
      <SettingsPage
        student={{ student_id: "UDBHAV", name: "Udbhav Yadav", email: "udbhav@klassed.ai", class_level: "12", target_neet_year: 2027, onboarded: true }}
        onLogout={() => undefined}
      />,
    );

    expect(await screen.findByText(/Tracked Models: 23/i)).toBeInTheDocument();
    expect(screen.getByText("0.1863")).toBeInTheDocument();
    expect(screen.getByText("Udbhav Yadav")).toBeInTheDocument();
    expect(screen.queryByText(/ready for its full implementation/i)).not.toBeInTheDocument();
  });

  it("AnalyticsPage loads real test sessions and renders Correct/Incorrect review badges", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        if (url.includes("/analytics")) {
          return jsonResponse({
            total_attempts: 2,
            correct_attempts: 1,
            accuracy: 0.5,
            topics_practiced: 1,
            subject_breakdown: [{ subject: "Physics", attempts: 2, correct: 1, accuracy: 0.5 }],
            recent_attempts: [],
            initial_assessment: null,
          });
        }
        if (url.includes("/test_sessions")) {
          return jsonResponse([
            {
              session_id: "sub-1",
              test_name: "Adaptive Practice #1",
              test_type: "adaptive",
              status: "completed",
              started_at: "2026-11-29T10:00:00",
              completed_at: "2026-11-29T10:00:00",
              paper_number: 1,
              score_percent: 50.0,
              correct_count: 1,
              incorrect_count: 1,
              unattempted_count: 0,
              total_questions: 2,
            },
          ]);
        }
        if (url.includes("/papers/1/review")) {
          return jsonResponse({
            paper_number: 1,
            total_questions: 2,
            correct_count: 1,
            score_percent: 50.0,
            questions: [
              { question_id: "Q1", topic_id: "Ray Optics", text: "Mirror formula?", options: ["A", "B", "C", "D"], correct_answer: "a", selected_option: "a", is_correct: true },
              { question_id: "Q2", topic_id: "Ray Optics", text: "Lens power?", options: ["A", "B", "C", "D"], correct_answer: "b", selected_option: "c", is_correct: false },
            ],
          });
        }
        return jsonResponse({});
      }),
    );

    render(<AnalyticsPage studentId="UDBHAV" />);
    const row = await screen.findByText("Adaptive Practice #1");
    expect(row).toBeInTheDocument();
    expect(screen.queryByText(/No test history yet/i)).not.toBeInTheDocument();

    fireEvent.click(row);
    expect(await screen.findByText("Mirror formula?")).toBeInTheDocument();
    expect(screen.getAllByText("Correct").length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText("Incorrect").length).toBeGreaterThanOrEqual(2);
    expect(screen.queryByText("In progress")).not.toBeInTheDocument();
  });
});
