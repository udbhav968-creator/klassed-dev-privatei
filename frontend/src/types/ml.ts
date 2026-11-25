// Shape of GET /students/{id}/air_estimate (only the fields the panel uses).
export type AirStatus = "ok" | "insufficient_evidence_for_air" | "no_scored_responses";
export type Trend = "rising" | "falling" | "stable" | null;

export interface AirNumbers {
  estimate: number;
  range_90: [number, number];
  percentile: number;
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
