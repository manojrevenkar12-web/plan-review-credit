import { motion, useReducedMotion } from "framer-motion";
import { useReport } from "./data/useReport";
import { Hero } from "./features/hero/Hero";
import { Rounds } from "./features/rounds/Rounds";
import { Credit } from "./features/credit/Credit";
import { Cases } from "./features/cases/Cases";
import { Levers } from "./features/levers/Levers";
import { Claims } from "./features/claims/Claims";
import { fmt, pct } from "./ui/format";
import "./app.css";

export default function App() {
  const { state, reload } = useReport();
  const reduce = useReducedMotion();
  const p = state.status === "ready" ? state.report.summary.platform : null;
  return (
    <main className="page">
      <header className="titleblock">
        <div className="titleblock__main">
          <p className="titleblock__project">Plan review · composite AI with credit assignment</p>
          <motion.h1 initial={reduce ? false : { opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.45, ease: [0.2, 0, 0, 1] }}>
            {p ? (
              <>The component credit assignment blames fixes {pct(p.top_repair_rate)} of wrong verdicts on its own.</>
            ) : (
              "Which part of the pipeline got the plan wrong?"
            )}
          </motion.h1>
          {p && (
            <p className="lede">
              Swapping in either of the other two fixes {pct(p.other_repair_rate)}. With routing built on that pipeline, {fmt(p.false_approvals_per_1k, 1)}{" "}
              wrong approvals per 1,000 plans, and a new drafting style learned within a few rounds.
            </p>
          )}
          <p className="lede small-lede">
            A segmenter reads walls and doors, a reader reads room tags, a measurer turns pixels into metres, and an exact rule engine applies the
            building code. When a verdict is wrong, the pipeline reruns with each component swapped for the truth, and the label budget goes to
            the one that caused it.
          </p>
        </div>
        <dl className="titleblock__meta">
          <div>
            <dt>Code</dt>
            <dd>6 rules: area, width, doors, travel, wet rooms, exits</dd>
          </div>
          <div>
            <dt>Rounds</dt>
            <dd>12 × 250 submissions, a new drafting style from round 5</dd>
          </div>
          <div>
            <dt>Results</dt>
            <dd>{state.status === "ready" ? state.report.source : "loading"}</dd>
          </div>
        </dl>
      </header>
      {state.status === "loading" && (
        <div className="skeleton" role="status" aria-label="Loading results">
          <div />
          <div />
          <div />
        </div>
      )}
      {state.status === "error" && (
        <div className="error" role="alert">
          <p>The results could not be loaded. {state.message}</p>
          <button onClick={reload}>Load again</button>
        </div>
      )}
      {state.status === "ready" && (
        <>
          <Hero report={state.report} />
          <Rounds report={state.report} />
          <Credit report={state.report} />
          <Cases report={state.report} />
          <Levers report={state.report} />
          <Claims claims={state.report.claims} />
        </>
      )}
    </main>
  );
}
