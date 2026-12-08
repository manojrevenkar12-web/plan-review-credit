import type { Report } from "../../data/types";
import { COMPONENTS, pct } from "../../ui/format";

/** One wrong verdict per component: the plan, what the segmenter saw, and the truth. */
export function Cases({ report }: { report: Report }) {
  if (!report.cases.length) {
    return (
      <section className="card" aria-labelledby="cases-title">
        <h2 id="cases-title">Three wrong verdicts</h2>
        <p className="muted">No example cases in this report. Run `python -m prc.cli readme` to draw them.</p>
      </section>
    );
  }
  return (
    <section className="cases" aria-labelledby="cases-title">
      <h2 id="cases-title">Three wrong verdicts, three different culprits</h2>
      <p className="muted small">Left to right: the submitted plan, walls (navy) and doors (red) as the segmenter saw them, and the truth.</p>
      <div className="cases__grid">
        {report.cases.map((c) => {
          const comp = COMPONENTS.find((x) => x.key === c.component)!;
          return (
            <article key={c.component} className="case">
              <img src={c.image} alt={`Plan in style ${c.style}, the segmenter's walls and doors, and the true walls and doors`} loading="lazy" />
              <h3 style={{ borderColor: comp.colour }}>{comp.name}</h3>
              <p className="small">
                The pipeline said <em>{c.pipeline_said}</em>. The truth: <em>{c.truth}</em>.
              </p>
              <div className="share" aria-label="Blame shares">
                {COMPONENTS.map((x) => (
                  <span key={x.key} style={{ flexGrow: Math.max(0.0001, c.shares[x.key]), background: x.colour }} title={`${x.name} ${pct(c.shares[x.key])}`} />
                ))}
              </div>
              <p className="small muted">
                {COMPONENTS.map((x) => `${x.name} ${pct(c.shares[x.key])}`).join(" · ")}
              </p>
            </article>
          );
        })}
      </div>
    </section>
  );
}
