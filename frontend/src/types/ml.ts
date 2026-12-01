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
    mode?: "point" | "range_only";
    confidence?: "standard" | "low";
    marks_range_all_label_assumptions?: [number, number];
    rank_range_all_label_assumptions?: [number, number];
    label_spread_marks?: number;
    raw_vs_equated_gap_marks?: number | null;
    mode_reason?: string;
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
  | { kind: "topic"; topicId: string; subject?: string; length?: number };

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

export interface DinaSkill {
  skill_id: string;
  name: string;
  description: string;
  mastery_probability: number;
  posterior_sd: number;
  attempts_count: number;
  correct_count: number;
  status: string;
}

export interface StudyPlanAction {
  rank: number;
  topic_id: string;
  subject: string;
  lesson_status: string;
  diagnostic_category: string;
  current_mastery_percent: number;
  decayed_mastery_percent: number;
  expected_marks_gain_720: number;
  blocking_prerequisites: string[];
  recommended_start_tier: string;
  recommended_drill_questions: number;
  what_to_improve: string;
}

export interface MlDiagnostics {
  student_id: string;
  experiment_arm?: string;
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
    elapsed_hours_since_last_attempt?: number;
    last_3_results: boolean[];
  }[];
  dina_cognitive_profile: {
    skills?: DinaSkill[];
    primary_cognitive_bottleneck?: { name?: string; mastery_probability?: number };
    cognitive_profile_certainty_percent?: number;
  };
  study_plan: {
    syllabus_coverage?: {
      total_chapters: number;
      practiced_chapters: number;
      untouched_chapters: number;
      coverage_percent: number;
      mastered_chapters: number;
      less_learned_chapters: number;
      retention_decay_alerts: number;
    };
    optimal_skip_policy?: {
      recommended_attempt_questions_per_180: number;
      recommended_skip_questions_per_180: number;
      expected_marks_gained_by_skipping: number;
    };
    improvement_action_table?: StudyPlanAction[];
  };
  attempt_telemetry?: {
    overall: TelemetryOverall;
    behavioral_psychometrics?: BehavioralPsychometrics;
    by_question_type: Record<string, QuestionTypeTelemetry>;
    weakest_subtopics: SubtopicTelemetry[];
    retraining_readiness: RetrainingReadiness;
  };
}

export interface TelemetryOverall {
  total_questions: number;
  attempted: number;
  correct: number;
  incorrect: number;
  accuracy: number | null;
  skipped_after_visit: number;
  not_visited: number;
  marked_for_review_count: number;
  total_revisits: number;
  total_answer_changes: number;
  total_time_ms: number;
  avg_time_attempted_sec: number;
  avg_time_skipped_sec: number;
}

export interface QuestionTypeTelemetry {
  total: number;
  attempted: number;
  skipped: number;
  correct: number;
  accuracy: number | null;
  avg_time_sec: number;
  avg_expected_sec: number;
  answer_changes: number;
}

export interface SubtopicTelemetry {
  chapter: string;
  subtopic_tag: string;
  subject: string;
  total: number;
  attempted: number;
  skipped: number;
  correct: number;
  accuracy: number | null;
  avg_time_sec: number;
  revisits: number;
  answer_changes: number;
}

export interface RetrainingReadiness {
  db_students_with_attempts: number;
  db_total_scored_attempts: number;
  irt_bkt_em_min_students: number;
  irt_bkt_em_min_attempts: number;
  deep_kt_min_students: number;
  ready_for_real_irt_bkt_retrain: boolean;
  ready_for_real_deep_kt_retrain: boolean;
}

export interface BehavioralPsychometrics {
  counts: {
    fluent_mastery: number;
    slow_mastery: number;
    conceptual_gap: number;
    second_guess_trap: number;
    time_sink_struggle: number;
    careless_slip_or_rush: number;
    rapid_guess: number;
    skipped_struggle: number;
    skipped_quick: number;
    not_visited: number;
  };
  rapid_guess_adjustment: {
    rapid_guess_items_excluded: number;
    raw_theta: number;
    filtered_theta: number;
    delta_theta: number;
  };
  insights: string[];
  basis: string;
}

export interface StudentTelemetry {
  student_id: string;
  paper_number: number | null;
  overall: TelemetryOverall;
  behavioral_psychometrics?: BehavioralPsychometrics;
  by_question_type: Record<string, QuestionTypeTelemetry>;
  by_subtopic: SubtopicTelemetry[];
  question_log: Record<string, unknown>[];
  retraining_readiness: RetrainingReadiness;
}

export interface TestSession {
  session_id: string;
  test_name: string;
  test_type: "adaptive" | "topic_wise" | "full_cbt" | "initial_assessment";
  status: "completed" | "in_progress";
  started_at: string;
  completed_at?: string | null;
  paper_number: number;
  score_percent: number;
  correct_count: number;
  incorrect_count: number;
  unattempted_count: number;
  total_questions: number;
}
