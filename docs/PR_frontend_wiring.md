## Frontend: make the adaptive, topic-wise and full-length tests work, and show the rank panel

Stacked on `ml/ml-integration-v1` (base branch = that branch, not `main`). The backend endpoints already exist there.

### What the student sees
- **Dashboard, Overview tab:** the "Rank estimate" panel (marks out of 720, rank range, "what to study first", college reach). It always shows the backend's reliability statement and an "Indicative, not a prediction" badge. Refresh reloads it.
- **Tests page:**
  - **Adaptive test** now uses the new adaptive logic (it used to start the full-length paper).
  - **Topic-wise test** opens a picker (subject groups, search, question counts) and starts a paper from that topic only.
  - **Full CBT test** starts the existing 180-question flow (it was "Coming soon").
- "Start next" after a paper repeats the same paper type.

### Changes to existing files (about 35 lines)
`App.tsx` (+~25: paper source state, three handlers, picker), `Dashboard.tsx` (+3: panel mount), `ExamScreen.tsx` (+7: optional `source` prop, question loading through `loadPaper`). Timer, palette, submission and the full-length flow are untouched. The three Test-centre card changes are a product decision: revert any of them if you prefer.
Backend: `GET /topics/pool_summary` now also returns each topic's `subject` (needed to group the picker).

### Tested
| Check | Result |
|---|---|
| `tsc --noEmit` (strict) and `vite build` | pass |
| 8 end-to-end UI scenarios (jsdom, mocked backend with a real AIR report) | all pass; deliberately breaking the wiring fails them |
| `python backend/tests/test_adaptive_engine.py` | 11 passed |
| `python backend/tests/test_ml_integration.py` | 6 passed |

### Not claimed
- Not run in a real browser, and the UI scenarios are not in the repo (no frontend test runner here).
- Rank values come from prior-based models on simulated validation only.

### Heads-up
The files above are being edited by the frontend team too: if `App.tsx`, `Dashboard.tsx` or `ExamScreen.tsx` change on `main`, this PR needs a rebase (small, anchored edits).
