import type { QuestionOut } from "../../types";
import type { PaperSource } from "../../types/ml";

export const EXAM_DURATION_SECONDS = 180 * 60;
export const EXAM_DURATION_MS = EXAM_DURATION_SECONDS * 1000;

export interface ExamDraft {
  submissionId: string;
  paperNumber: number;
  source?: PaperSource;
  deadlineAt: number;
  questions: QuestionOut[];
  selectedIndex: number | null;
  answers: Record<number, number>;
  visited: number[];
  marked: number[];
  timeByQuestion: Record<number, number>;
  visitsByQuestion?: Record<number, number>;
  answerChangesByQuestion?: Record<number, number>;
  submissionRequested: boolean;
}

function draftKey(studentId: string, initialAssessment: boolean) {
  return `klassed.exam.${initialAssessment ? "initial" : "full"}.${studentId}`;
}

export function readExamDraft(studentId: string, initialAssessment: boolean): ExamDraft | null {
  try {
    const value = sessionStorage.getItem(draftKey(studentId, initialAssessment));
    return value ? JSON.parse(value) as ExamDraft : null;
  } catch {
    return null;
  }
}

export function saveExamDraft(studentId: string, initialAssessment: boolean, draft: ExamDraft | null) {
  try {
    const key = draftKey(studentId, initialAssessment);
    if (draft) sessionStorage.setItem(key, JSON.stringify(draft));
    else sessionStorage.removeItem(key);
  } catch {
    // The in-memory exam stays usable when browser storage is unavailable.
  }
}
