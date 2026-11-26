import { Button } from "../../components/ui/Button";
import klassedLogo from "../../../klassed-logo.png";
import { Card } from "../../components/ui/Card";

interface InitialAssessmentInstructionsPageProps {
  onStart: () => void;
}

export function InitialAssessmentInstructionsPage({ onStart }: InitialAssessmentInstructionsPageProps) {
  return (
    <main className="min-h-screen bg-surface px-4 py-6 text-midnight-950 sm:px-8 sm:py-10">
      <div className="mx-auto max-w-4xl">
        <img src={klassedLogo} alt="Klassed" className="mb-6 h-9 w-auto" />

        <header className="rounded-xl2 bg-midnight-950 px-6 py-7 text-white sm:px-9 sm:py-9">
          <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">Initial NEET Assessment</h1>
          <p className="mt-3 max-w-xl text-sm leading-6 text-slate-200 sm:text-base">
            This required assessment measures your starting point in Physics, Chemistry, and Biology.
            Your dashboard uses the results to show where you’re strong and which topics need more practice.
          </p>
        </header>

        <Card className="mt-5 sm:p-8">
          <h2 className="text-xl font-semibold">Test overview</h2>
          <dl className="mt-4 grid gap-3 sm:grid-cols-3">
            <div className="rounded-xl bg-surface p-4">
              <dt className="text-sm font-medium text-midnight-700">Questions</dt>
              <dd className="mt-1 font-semibold">180 questions</dd>
              <dd className="mt-1 text-sm leading-5 text-midnight-700">45 Physics, 45 Chemistry, 90 Biology</dd>
            </div>
            <div className="rounded-xl bg-surface p-4">
              <dt className="text-sm font-medium text-midnight-700">Time limit</dt>
              <dd className="mt-1 font-semibold">180 minutes</dd>
              <dd className="mt-1 text-sm leading-5 text-midnight-700">The test submits automatically when time runs out.</dd>
            </div>
            <div className="rounded-xl bg-surface p-4">
              <dt className="text-sm font-medium text-midnight-700">Marks</dt>
              <dd className="mt-1 font-semibold">Score out of 100%</dd>
              <dd className="mt-1 text-sm leading-5 text-midnight-700">
                Your score is the percentage of all questions you answer correctly. There is no negative marking.
              </dd>
            </div>
          </dl>

          <section aria-labelledby="assessment-instructions-title" className="mt-6 border-t border-slate-200 pt-6">
            <h2 id="assessment-instructions-title" className="text-xl font-semibold">Test instructions</h2>
            <ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-6 text-midnight-700">
              <li>Choose one answer per question. You can change or clear your selection before submitting.</li>
              <li>Use the question palette to jump between questions and mark any you want to review.</li>
              <li>Keep this tab open so your answers can be submitted when time runs out.</li>
              <li>Review your answers, then select <strong>Submit test</strong> and confirm to finish.</li>
            </ul>
          </section>

          <div className="mt-6 flex justify-end border-t border-slate-200 pt-6">
            <Button type="button" size="lg" onClick={onStart} className="w-full sm:w-auto">
              Start assessment <span aria-hidden="true">→</span>
            </Button>
          </div>
        </Card>
      </div>
    </main>
  );
}
