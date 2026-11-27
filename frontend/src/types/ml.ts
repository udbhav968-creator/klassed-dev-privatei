// Shape of GET /students/{id}/air_estimate (only the fields the panel uses).
export type AirStatus = "ok" | "insufficient_evidence_for_air" | "no_scored_responses";
export type Trend = "rising" | "falling" | "stable" | null;

export interface PaperYearScenario {
  general_cutoff: number;
  candidates_appeared: number;
  score_on_reference_scale: number;
  percentile: number;
  air: number;
}

export interface AirNumbers {
  estimate: number;
  range_90: [number, number];
  percentile: number;
  paper_year_scenarios?: Record<string, PaperYearScenario>;
  paper_year_spread?: [number, number];
  range_if_assumptions_wrong: [number, number];
  display: {
    estimate: number;
    range_90: [number, number];
    range_if_assumptions_wrong: [number, number];
    note: string;
  };
}

export interface FocusChapter {
  chapter: string;
  subject: string;
  mastery: number;
  evidence: "measured" | "prior_only";
  expected_questions_per_neet_paper: number;
  pyq_trend: Trend;
  marks_at_stake_if_target_reached: number;
  air_places_gained_if_target_reached: number | null;
  in_syllabus: boolean;
}

export interface CollegeReach {
  college_tier: string;
  probability_percent: number;
  status: "SECURE" | "COMPETITIVE" | "REACH" | "UNLIKELY";
}

export interface AirEstimate {
  status: AirStatus;
  reason?: string | null;
  air: AirNumbers | null;
  scores?: {
    raw_marks_this_attempt: number;
    equated_neet_marks: number | null;
    interval_90: [number, number] | null;
  };
  mock_difficulty?: { verdict: string; gap_marks: number } | null;
  reliability?: { statement: string; basis: string; direction_of_label_risk?: string };
  college_reach?: CollegeReach[] | null;
  focus_chapters?: FocusChapter[];
  trend_watchlist?: { chapter: string; subject: string; mastery: number }[];
  request?: { scope: string; paper_number: number | null; attempt_rows: number };
}

export interface AirEstimateOptions {
  scope?: "latest" | "all";
  paperNumber?: number;
  syllabusMode?: "all" | "nmc_reduced";
}

export type PaperSource =
  | { kind: "full" }
  | { kind: "adaptive"; length?: number }
  | { kind: "topic"; topicId: string; length?: number };

export interface TopicPoolRow {
  topic_id: string;
  subject?: string | null;
  questions: number;
  by_tier: { basic: number; medium: number; advanced: number };
  non_repeating_papers: number;
}

export interface SocraticRemediation {
  question_id: string;
  topic_id: string;
  subtopic_tag: string;
  ncert_reference: string;
  retrieval_confidence: number;
  core_concept_anchor: string;
  key_formulas: string[];
  misconception_diagnosis: string;
  distractor_trap_taxonomy: string;
  socratic_guiding_questions: string[];
  guided_derivation_steps: string[];
  prerequisite_chain: string[];
  retrieval_latency_ms: number;
  qa_engine_mode: string;
  multilingual_support?: {
    language: string;
    chapter_hi: string;
    subject_hi: string;
    trap_label_hi: string;
    trap_explanation_hi: string;
    core_terms: string[];
    socratic_tip_hi: string;
  } | null;
}

export interface MlDiagnostics {
  student_id: string;
  irt_profile: {
    theta: number;
    theta_sem: number;
    answers_used: number;
  };
  topic_progression: {
    topic_id: string;
    level: "basic" | "medium" | "advanced";
    pace_flag: string;
    streak: number;
    topic_theta: number;
    topic_theta_sem: number;
    mastery_estimate: number;
    last_3_results: boolean[];
  }[];
  dina_cognitive_profile: Record<string, unknown>;
  study_plan: Record<string, unknown>;
}
