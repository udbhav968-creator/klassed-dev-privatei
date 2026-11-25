import type { AirEstimate, AirEstimateOptions } from "../types/ml";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

export async function getAirEstimate(studentId: string, options: AirEstimateOptions = {}): Promise<AirEstimate> {
  const params = new URLSearchParams();
  if (options.scope) params.set("scope", options.scope);
  if (options.paperNumber !== undefined) params.set("paper_number", String(options.paperNumber));
  if (options.syllabusMode) params.set("syllabus_mode", options.syllabusMode);
  const query = params.toString();
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}/students/${encodeURIComponent(studentId)}/air_estimate${query ? `?${query}` : ""}`);
  } catch {
    throw new Error("Could not reach the backend. Is the server running?");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      // not JSON: keep the status text
    }
    throw new Error(detail);
  }
  return res.json() as Promise<AirEstimate>;
}
