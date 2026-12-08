import { motion, useReducedMotion } from "framer-motion";
import type { Report } from "../../data/types";
import { DESIGN_COLOUR, fmt, pct } from "../../ui/format";

const ORDER = ["human_only", "end_to_end", "first_deployment", "platform"];

/** Reviewer hours per 1,000 plans, and the wrong approvals that came with them. */
export function Hero({ report }: { report: Report }) {
  const reduce = useReducedMotion();
  const s = report.summary;
  const max = Math.max(...ORDER.map((k) => s[k].review_hours_per_1k ?? 0));
  return (
    <section className="hero" aria-labelledby="hours-title">
      <h2 id="hours-title" className="visually-hidden">
        Reviewer hours per 1,000 plans
      </h2>
      <div className="hero__table" role="table" aria-label="Reviewer hours and wrong approvals by design">
        <div className="hero__head" role="row">
          <span role="columnheader">Design</span>
          <span role="columnheader">Reviewer hours per 1,000 plans</span>
          <span role="columnheader" className="num">
            Hours
          </span>
          <span role="columnheader" className="num">
            Wrong approvals /1k
          </span>
        </div>
        {ORDER.map((k, i) => {
          const h = s[k].review_hours_per_1k ?? 0;
          const fa = s[k].false_approvals_per_1k ?? 0;
          return (
            <div className={`hero__row${k === "platform" ? " is-platform" : ""}`} role="row" key={k}>
              <span role="cell">{report.labels[k]}</span>
              <span role="cell" className="hero__track">
                <motion.span
                  className="hero__bar"
                  style={{ background: DESIGN_COLOUR[k], width: `${(100 * h) / max}%`, transformOrigin: "left" }}
                  initial={reduce ? false : { scaleX: 0 }}
                  animate={{ scaleX: 1 }}
                  transition={{ duration: 0.5, delay: 0.08 * i, ease: [0.2, 0, 0, 1] }}
                />
              </span>
              <span role="cell" className="num hero__n">
                {fmt(h)}
              </span>
              <span role="cell" className={`num${fa > 2 ? " is-red" : ""}`}>{k === "human_only" ? "0" : fmt(fa, 1)}</span>
            </div>
          );
        })}
      </div>
      <p className="small muted">
        Each plan a reviewer checks costs 40 minutes; audits of automatic decisions and labels bought for retraining are counted too. Automation:{" "}
        {ORDER.slice(1)
          .map((k) => `${report.labels[k]} ${pct(s[k].automation)}`)
          .join(", ")}
        . Average over the {report.source}.
      </p>
    </section>
  );
}
