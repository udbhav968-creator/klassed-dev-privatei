import { useEffect, useMemo, useState } from "react";
import { Card } from "../../components/ui/Card";
import { getTopicPoolSummary } from "../../lib/mlApi";
import type { TopicPoolRow } from "../../types/ml";

const SUBJECTS = ["Physics", "Chemistry", "Biology"];
const MIN_QUESTIONS = 5;

interface TopicPickerProps {
  onPick: (topicId: string) => void;
  onClose: () => void;
}

export function TopicPicker({ onPick, onClose }: TopicPickerProps) {
  const [rows, setRows] = useState<TopicPoolRow[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState("");

  useEffect(() => {
    let cancelled = false;
    getTopicPoolSummary()
      .then((data) => {
        if (!cancelled) setRows(data);
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Could not load topics.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const grouped = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const filtered = rows.filter((r) => !needle || r.topic_id.toLowerCase().includes(needle));
    return SUBJECTS.map((subject) => ({
      subject,
      topics: filtered.filter((r) => r.subject === subject).sort((a, b) => a.topic_id.localeCompare(b.topic_id)),
    })).filter((g) => g.topics.length > 0);
  }, [rows, query]);

  return (
    <Card className="mt-6 flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="text-sm font-semibold text-midnight-950">Pick a topic</p>
          <p className="text-xs text-midnight-700/60">You get questions from this topic only, easy to hard, without repeating ones you have already seen.</p>
        </div>
        <button type="button" onClick={onClose} className="rounded-lg px-3 py-1.5 text-xs font-semibold text-midnight-700 hover:bg-midnight-900/5">
          Close
        </button>
      </div>

      <input
        type="search"
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        placeholder="Search topics"
        aria-label="Search topics"
        className="w-full rounded-xl border border-midnight-900/10 bg-white px-3 py-2 text-sm text-midnight-950 outline-none focus:border-brand-blue"
      />

      {loading && <p className="text-sm text-midnight-700/60">Loading topics...</p>}
      {error && <p className="text-sm text-signal-incorrect">{error}</p>}
      {!loading && !error && grouped.length === 0 && <p className="text-sm text-midnight-700/60">No topics match your search.</p>}

      <div className="grid gap-5 lg:grid-cols-3">
        {grouped.map((group) => (
          <div key={group.subject}>
            <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-brand-blue">{group.subject}</p>
            <ul className="flex flex-col gap-1.5">
              {group.topics.map((topic) => {
                const disabled = topic.questions < MIN_QUESTIONS;
                return (
                  <li key={topic.topic_id}>
                    <button
                      type="button"
                      disabled={disabled}
                      onClick={() => onPick(topic.topic_id)}
                      className="flex w-full items-center justify-between rounded-lg border border-midnight-900/[0.08] bg-white px-3 py-2 text-left text-sm text-midnight-950 transition hover:border-brand-blue disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <span>{topic.topic_id}</span>
                      <span className="ml-3 shrink-0 text-xs text-midnight-700/60">{topic.questions} questions</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </div>
    </Card>
  );
}
