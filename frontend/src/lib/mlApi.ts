import type { QuestionOut } from "../types";
import type {
  AirEstimate,
  AirEstimateOptions,
  MlDiagnostics,
  PaperSource,
  SocraticRemediation,
  StudentTelemetry,
  TestSession,
  TopicPoolRow,
} from "../types/ml";
import { ApiError, api } from "./api";
import { authHeaders, clearSession } from "./session";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

async function getJson<T>(path: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, { headers: authHeaders() });
  } catch {
    throw new ApiError("Could not reach the backend. Is the server running?", 0);
  }
  if (res.status === 401) {
    // Token missing, expired or for another student: sign out so the login screen shows.
    clearSession();
    window.location.reload();
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      // not JSON: keep the status text
    }
    throw new ApiError(detail, res.status);
  }
  return res.json() as Promise<T>;
}

export function getAirEstimate(studentId: string, options: AirEstimateOptions = {}): Promise<AirEstimate> {
  const params = new URLSearchParams();
  if (options.scope) params.set("scope", options.scope);
  if (options.paperNumber !== undefined) params.set("paper_number", String(options.paperNumber));
  if (options.syllabusMode) params.set("syllabus_mode", options.syllabusMode);
  const query = params.toString();
  return getJson<AirEstimate>(`/students/${encodeURIComponent(studentId)}/air_estimate${query ? `?${query}` : ""}`);
}

export function getTopicPoolSummary(): Promise<TopicPoolRow[]> {
  return getJson<TopicPoolRow[]>("/topics/pool_summary");
}

export function getQuestionRemediation(
  studentId: string,
  questionId: string,
  selectedOption?: string | null,
  language: "en" | "hi" = "en",
): Promise<SocraticRemediation> {
  const params = new URLSearchParams();
  if (selectedOption) params.set("selected_option", selectedOption);
  params.set("language", language);
  return getJson<SocraticRemediation>(
    `/students/${encodeURIComponent(studentId)}/remediation/${encodeURIComponent(questionId)}?${params.toString()}`,
  );
}

export function getMlDiagnostics(studentId: string, topKActions = 10): Promise<MlDiagnostics> {
  return getJson<MlDiagnostics>(
    `/students/${encodeURIComponent(studentId)}/ml_diagnostics?top_k_actions=${topKActions}`,
  );
}

export function getStudentTelemetry(studentId: string, paperNumber?: number): Promise<StudentTelemetry> {
  const query = paperNumber !== undefined ? `?paper_number=${paperNumber}` : "";
  return getJson<StudentTelemetry>(
    `/students/${encodeURIComponent(studentId)}/telemetry${query}`,
  );
}

export function getTestSessions(studentId: string): Promise<TestSession[]> {
  return getJson<TestSession[]>(`/students/${encodeURIComponent(studentId)}/test_sessions`);
}

export function getModelProvenance(): Promise<{
  real_student_attempts: number;
  student_training_status: string;
  passed: boolean;
  models: { id: string; name: string; basis: string; validated_on_real_students: boolean }[];
}> {
  return getJson("/mlops/model_provenance");
}

export function getLiveCalibration(): Promise<{
  total_serving_logs: number;
  total_test_attempts: number;
  matched_served_attempts: number;
  mean_predicted_p: number | null;
  observed_accuracy: number | null;
  brier_score: number | null;
  ece_10bin: number | null;
  drift_alert: boolean;
}> {
  return getJson("/mlops/live_calibration");
}

// One entry point for every paper type: full length (existing /next_paper), adaptive, or topic-wise.
export function loadPaper(studentId: string, source?: PaperSource): Promise<QuestionOut[]> {
  const id = encodeURIComponent(studentId);
  if (source?.kind === "adaptive") {
    return getJson<QuestionOut[]>(`/students/${id}/adaptive_paper${source.length ? `?length=${source.length}` : ""}`);
  }
  if (source?.kind === "topic") {
    const length = source.length ? `&length=${source.length}` : "";
    const subject = source.subject ? `&subject=${encodeURIComponent(source.subject)}` : "";
    return getJson<QuestionOut[]>(`/students/${id}/topic_paper?topic_id=${encodeURIComponent(source.topicId)}${subject}${length}`);
  }
  return api.getNextPaper(studentId);
}
