import { useState } from "react";
import { Card } from "../../components/ui/Card";

const gettingStarted = [
  "Create your account and complete onboarding.",
  "Take the mandatory initial assessment.",
  "Review your baseline result on the dashboard.",
  "Choose adaptive, topic-wise or full CBT practice.",
];

const testModes = [
  {
    title: "Adaptive Test",
    description:
      "Practice questions selected according to your topic mastery and recent performance.",
  },
  {
    title: "Topic-Wise Test",
    description:
      "Focus on a specific subject, chapter or topic that needs improvement.",
  },
  {
    title: "Full CBT Test",
    description:
      "Experience a complete NEET-style examination with Physics, Chemistry and Biology sections.",
  },
];

const preparationTips = [
  {
    subject: "Physics",
    color: "text-brand-blue",
    tips: "Strengthen concepts, formulas and numerical problem-solving. Show units and revision steps clearly.",
  },
  {
    subject: "Chemistry",
    color: "text-brand-orange",
    tips: "Revise NCERT concepts and reactions regularly. Mix formula-based, conceptual and factual questions.",
  },
  {
    subject: "Biology",
    color: "text-brand-green-dark",
    tips: "Prioritize NCERT, diagrams, terminology and repeated revision. Use active recall instead of re-reading.",
  },
];

const faqs = [
  {
    question: "What is an Adaptive Test?",
    answer:
      "An Adaptive Test selects practice questions using your topic mastery, accuracy and recent progress. It is intended for personalized practice rather than a fixed full-length paper.",
  },
  {
    question: "Can I practice individual chapters?",
    answer:
      "Yes. Open Tests -> Topic-wise Test (or click Practice -> next to any weak chapter in your Dashboard Rank Estimate or AI Study Plan) to drill any of the 64 NEET chapters with non-repeating questions.",
  },
  {
    question: "Where can I find previous test results?",
    answer:
      "Open the Analytics section to review your complete test history, test-type averages, subject-wise breakdown, and question-by-question post-exam review.",
  },
  {
    question: "Can I retake a test?",
    answer:
      "You can start another available adaptive practice paper from the dashboard or Tests section. Previous attempts should remain available for comparison.",
  },
  {
    question: "What happens if my test gets interrupted?",
    answer:
      "Do not refresh or close the test window during an attempt. Answers that were not submitted may not be recorded; return to the test and submit it before leaving.",
  },
  {
    question: "How is my initial assessment used?",
    answer:
      "The first assessment establishes a baseline for your NEET preparation. Its score and recorded answers help your dashboard show subject and topic performance.",
  },
];

export function GuidePage() {
  const [openFaq, setOpenFaq] = useState<number | null>(0);

  return (
    <div className="space-y-6 sm:space-y-7">
      <section className="relative overflow-hidden rounded-2xl bg-midnight-950 p-6 text-white shadow-card sm:p-8">
        <div className="pointer-events-none absolute -right-16 -top-20 h-64 w-64 rounded-full border-[34px] border-brand-blue/20" />
        <div className="relative max-w-2xl">
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-brand-green">
            Klassed Help Centre
          </p>
          <h1 className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">
            Everything you need to prepare with confidence
          </h1>
          <p className="mt-3 text-sm leading-7 text-white/65 sm:text-base">
            Learn how to use Klassed, prepare for different test formats and understand your performance.
          </p>
        </div>
      </section>

      <section>
        <SectionHeading
          title="Getting Started"
          subtitle="Follow these steps for a smooth first experience."
        />
        <Card className="grid gap-3 p-4 sm:grid-cols-2 sm:p-5">
          {gettingStarted.map((step, index) => (
            <div
              key={step}
              className="flex items-start gap-3 rounded-xl border border-midnight-900/[0.08] p-4"
            >
              <span className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-brand-blue/10 text-sm font-bold text-brand-blue">
                {index + 1}
              </span>
              <p className="pt-1 text-sm leading-6 text-midnight-900">{step}</p>
            </div>
          ))}
        </Card>
      </section>

      <section>
        <SectionHeading
          title="How to Use Klassed"
          subtitle="Choose the practice format that matches your goal."
        />
        <div className="grid gap-4 lg:grid-cols-3">
          {testModes.map((mode, index) => (
            <Card key={mode.title} className="p-5">
              <span className="grid h-9 w-9 place-items-center rounded-lg bg-midnight-900/[0.06] text-sm font-bold text-midnight-950">
                {index + 1}
              </span>
              <h2 className="mt-4 text-base font-semibold text-midnight-950">{mode.title}</h2>
              <p className="mt-2 text-sm leading-6 text-midnight-700/65">{mode.description}</p>
            </Card>
          ))}
        </div>
      </section>

      <section>
        <SectionHeading
          title="Test Instructions"
          subtitle="Important habits for a smooth and accurate attempt."
        />
        <Card className="p-5">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {[
              "Read every question carefully.",
              "Manage time across sections.",
              "Review unanswered questions.",
              "Check selected answers before submitting.",
              "Mark difficult questions for review.",
              "Do not refresh or close the test during an attempt.",
            ].map((instruction) => (
              <div
                key={instruction}
                className="flex items-start gap-2 rounded-lg bg-midnight-900/[0.025] px-3 py-3"
              >
                <span className="mt-1 h-2 w-2 shrink-0 rounded-full bg-brand-green" />
                <p className="text-sm leading-6 text-midnight-700">{instruction}</p>
              </div>
            ))}
          </div>
        </Card>
      </section>

      <section>
        <SectionHeading
          title="NEET Preparation Tips"
          subtitle="Build a balanced subject-wise preparation routine."
        />
        <div className="grid gap-4 lg:grid-cols-3">
          {preparationTips.map((item) => (
            <Card key={item.subject} className="p-5">
              <h2 className={`text-base font-semibold ${item.color}`}>{item.subject}</h2>
              <p className="mt-2 text-sm leading-7 text-midnight-700/65">{item.tips}</p>
            </Card>
          ))}
        </div>
      </section>

      <section>
        <SectionHeading
          title="Understanding Analytics"
          subtitle="Use results to decide what to practice next."
        />
        <Card className="grid gap-4 p-5 md:grid-cols-2">
          {[
            ["Track overall accuracy", "See how many submitted answers are correct and identify careless mistakes."],
            ["Review subject performance", "Compare Physics, Chemistry and Biology to find your strongest and weakest areas."],
            ["Study weak topics", "Use topic mastery levels to choose focused practice in weaker chapters."],
            ["Monitor improvement", "Compare later tests with earlier attempts instead of judging a single score."],
          ].map(([title, description]) => (
            <div key={title} className="rounded-xl border border-midnight-900/[0.08] p-4">
              <p className="text-sm font-semibold text-midnight-950">{title}</p>
              <p className="mt-1 text-sm leading-6 text-midnight-700/60">{description}</p>
            </div>
          ))}
        </Card>
      </section>

      <section>
        <SectionHeading title="Frequently Asked Questions" subtitle="Quick answers to common platform questions." />
        <Card className="divide-y divide-midnight-900/[0.07] p-0">
          {faqs.map((faq, index) => {
            const open = openFaq === index;
            return (
              <div key={faq.question}>
                <button
                  type="button"
                  aria-expanded={open}
                  onClick={() => setOpenFaq(open ? null : index)}
                  className="flex w-full items-center justify-between gap-4 px-5 py-4 text-left sm:px-6"
                >
                  <span className="text-sm font-semibold text-midnight-950">{faq.question}</span>
                  <span className="grid h-7 w-7 shrink-0 place-items-center rounded-full bg-midnight-900/[0.05] text-midnight-700">
                    {open ? "−" : "+"}
                  </span>
                </button>
                {open && (
                  <p className="px-5 pb-5 text-sm leading-7 text-midnight-700/65 sm:px-6">
                    {faq.answer}
                  </p>
                )}
              </div>
            );
          })}
        </Card>
      </section>

      <section className="rounded-2xl border border-brand-blue/15 bg-brand-blue/[0.04] p-5 sm:p-6">
        <div className="flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-brand-blue">
              Contact Support
            </p>
            <h2 className="mt-2 text-lg font-semibold text-midnight-950">
              Need help with an account or test?
            </h2>
            <p className="mt-1 text-sm leading-6 text-midnight-700/65">
              Email our support team for account, test or technical assistance.
            </p>
          </div>
          <div className="flex shrink-0 flex-col gap-2 sm:items-end">
            <a
              href="mailto:support@klassed.com"
              className="inline-flex items-center justify-center rounded-xl bg-midnight-950 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-midnight-800"
            >
              Contact Support
            </a>
            <a
              href="mailto:support@klassed.com"
              className="text-sm font-semibold text-brand-blue hover:underline"
            >
              support@klassed.com
            </a>
          </div>
        </div>
      </section>
    </div>
  );
}

function SectionHeading({
  title,
  subtitle,
}: {
  title: string;
  subtitle: string;
}) {
  return (
    <div className="mb-3">
      <h2 className="text-lg font-semibold text-midnight-950 sm:text-xl">{title}</h2>
      <p className="mt-0.5 text-sm text-midnight-700/60">{subtitle}</p>
    </div>
  );
}
