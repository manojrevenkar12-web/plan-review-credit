import { useState } from "react";
import type { Report } from "../../data/types";
import { COMPONENTS, pct } from "../../ui/format";

const W = 760;
const H = 230;
const PAD = { l: 52, r: 12, t: 22, b: 30 };

/** Which component caused the platform's wrong verdicts, round by round (Shapley shares). */
export function Credit({ report }: { report: Report }) {
  const [hover, setHover] = useState<number | null>(null);
  const rows = report.credit;
  const n = rows.length;
  const slot = (W - PAD.l - PAD.r) / n;
  const bw = Math.min(34, slot - 10);
  const y = (v: number) => PAD.t + (1 - v) * (H - PAD.t - PAD.b);
  const p = report.summary.platform;
  return (
    <section className="card" aria-labelledby="credit-title">
      <div className="card__head">
        <div>
          <h2 id="credit-title">Who got it wrong</h2>
          <p className="muted small">
            For every wrong verdict the pipeline reruns with each set of components swapped for the truth. A component's share is its Shapley value:
            how much swapping it in fixes the verdict, averaged over every order. Swapping in the top component alone fixed {pct(p.top_repair_rate)} of
            wrong verdicts; swapping in one of the others, {pct(p.other_repair_rate)}.
          </p>
        </div>
        <ul className="legend" aria-label="Components">
          {COMPONENTS.map((c) => (
            <li key={c.key}>
              <i style={{ background: c.colour }} />
              {c.name}
            </li>
          ))}
        </ul>
      </div>
      <div className="chart" onMouseLeave={() => setHover(null)}>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Share of blame per component by round for the platform">
          {[0, 0.5, 1].map((t) => (
            <g key={t}>
              <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} className="chart__grid" />
              <text x={PAD.l - 8} y={y(t) + 4} textAnchor="end" className="chart__tick">
                {pct(t)}
              </text>
            </g>
          ))}
          {rows.map((r, i) => {
            const cx = PAD.l + slot * (i + 0.5);
            let acc = 0;
            return (
              <g key={r.round} onMouseEnter={() => setHover(i)} opacity={hover === null || hover === i ? 1 : 0.55}>
                <rect x={cx - slot / 2} y={PAD.t} width={slot} height={H - PAD.t - PAD.b} fill="transparent" />
                {r.wrong > 0 &&
                  COMPONENTS.map((c) => {
                    const share = r.shares[c.key] / r.wrong;
                    const top = acc + share;
                    const el = (
                      <rect
                        key={c.key}
                        x={cx - bw / 2}
                        y={y(top) + 1}
                        width={bw}
                        height={Math.max(0, y(acc) - y(top) - 2)}
                        rx={acc === 0 ? 0 : 2}
                        fill={c.colour}
                      />
                    );
                    acc = top;
                    return el;
                  })}
                <text x={cx} y={PAD.t - 7} textAnchor="middle" className="chart__tick">
                  {r.wrong}
                </text>
                <text x={cx} y={H - 8} textAnchor="middle" className={`chart__tick${r.round === report.shift_round ? " is-strong" : ""}`}>
                  {r.round}
                </text>
              </g>
            );
          })}
        </svg>
        {hover !== null && rows[hover].wrong > 0 && (
          <div className="tooltip" style={{ left: `${(100 * (PAD.l + slot * (hover + 0.5))) / W}%` }} role="status">
            <strong>
              Round {rows[hover].round}: {rows[hover].wrong} wrong verdicts
            </strong>
            {COMPONENTS.map((c) => (
              <span key={c.key}>
                <i style={{ background: c.colour }} /> {c.name}: {pct(rows[hover].shares[c.key] / rows[hover].wrong)}
              </span>
            ))}
          </div>
        )}
      </div>
      <p className="small muted">The number above each bar is the count of wrong verdicts that round, routed or not.</p>
    </section>
  );
}
