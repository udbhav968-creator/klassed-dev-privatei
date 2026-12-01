/**
 * Local persistence for "who is logged in right now".
 *
 * Signup/login return the Student row plus a signed `access_token`. We cache
 * both in localStorage so a page refresh keeps the student signed in, and
 * send the token as `Authorization: Bearer ...` on every student request.
 */
import type { Student } from "../types/auth";

const STORAGE_KEY = "klassed.student";

export function saveSession(student: Student): void {
  // Onboarding returns the Student row without a token: keep the one we have.
  const token = student.access_token ?? loadSession()?.access_token;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(token ? { ...student, access_token: token } : student));
}

export function authHeaders(): Record<string, string> {
  const token = loadSession()?.access_token;
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export function loadSession(): Student | null {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as Student;
  } catch {
    localStorage.removeItem(STORAGE_KEY);
    return null;
  }
}

export function clearSession(): void {
  localStorage.removeItem(STORAGE_KEY);
}
