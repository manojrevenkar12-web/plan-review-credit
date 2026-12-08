import { useState } from "react";
import type { Report, Round } from "../../data/types";
import { DESIGN_COLOUR, fmt, pct } from "../../ui/format";
import { Segmented } from "../../ui/Segmented";

type MetricKey = "auto" | "accuracy_B" | "false_approvals";
const METRICS: { value: MetricKey; label: string; axis: string; fmt: (v: number) => string }[] = [
  { value: "auto", label: "Decided without a reviewer", axis: "share of plans", fmt: (v) => pct(v) },
  { value: "accuracy_B", label: "Right on the new style", axis: "share of new-style plans", fmt: (v) => pct(v) },
  { value: "false_approvals", label: "Wrong approvals", axis: "plans per round of 250", fmt: (v) => fmt(v) },
];
const SHOWN = ["first_deployment", "end_to_end", "platform"];
const W = 760;
const H = 280;
const PAD = { l: 52, r: 132, t: 14, b: 30 };

/** One line per design, round by round, with the arrival of the new drafting style marked. */
export function Rounds({ report }: { report: Report }) {
  const [metric, setMetric] = useState<MetricKey>("auto");
  const [hover, setHover] = useState<number | null>(null);
  const m = METRICS.find((x) => x.value === metric)!;
  const rounds = report.series.platform.map((r) => r.round);
  const val = (r: Round) => (r[metric] as number | null) ?? null;
  const all = SHOWN.flatMap((k) => (report.series[k] ?? []).map(val)).filter((v): v is number => v !== null);
  const ymax = metric === "false_approvals" ? Math.max(4, ...all) : 1;
  const x = (i: number) => PAD.l + (i / (rounds.length - 1)) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - v / ymax) * (H - PAD.t - PAD.b);
  const ticks = metric === "false_approvals" ? [0, Math.round(ymax / 2), Math.round(ymax)] : [0, 0.5, 1];
  const shiftX = x(report.shift_round - 1) - (x(1) - x(0)) / 2;
  return (
    <section className="card" aria-labelledby="rounds-title">
      <div className="card__head">
        <div>
          <h2 id="rounds-title">Round by round</h2>
          <p className="muted small">
            250 submissions a round. From round {report.shift_round}, half come from a new submitter whose CAD export draws walls, doors and room
            tags differently, at a finer scale (shaded).
          </p>
        </div>
        <Segmented label="Measure" options={METRICS.map(({ value, label }) => ({ value, label }))} value={metric} onChange={setMetric} />
      </div>
      <div className="chart" onMouseLeave={() => setHover(null)}>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${m.label} by round for each design`}>
          <rect x={shiftX} y={PAD.t} width={W - PAD.r - shiftX} height={H - PAD.t - PAD.b} className="chart__shift" />
          {ticks.map((t) => (
            <g key={t}>
              <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} className="chart__grid" />
              <text x={PAD.l - 8} y={y(t) + 4} textAnchor="end" className="chart__tick">
                {m.fmt(t)}
              </text>
            </g>
          ))}
          {rounds.map((r, i) => (
            <text key={r} x={x(i)} y={H - 8} textAnchor="middle" className="chart__tick">
              {r}
            </text>
          ))}
          {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={PAD.t} y2={H - PAD.b} className="chart__cross" />}
          {SHOWN.map((k) => {
            const pts = (report.series[k] ?? []).map((r, i) => [i, val(r)] as const).filter(([, v]) => v !== null) as [number, number][];
            if (!pts.length) return null;
            const d = pts.map(([i, v], j) => `${j ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
            const [li, lv] = pts[pts.length - 1];
            return (
              <g key={k}>
                <path d={d} fill="none" stroke={DESIGN_COLOUR[k]} strokeWidth={2} />
                {pts.map(([i, v]) => (
                  <circle key={i} cx={x(i)} cy={y(v)} r={hover === i ? 4.5 : 2.5} fill={DESIGN_COLOUR[k]} stroke="var(--sheet)" strokeWidth={1.5} />
                ))}
                <text x={x(li) + 10} y={y(lv) + 4} className="chart__label">
                  {report.labels[k]}
                </text>
              </g>
            );
          })}
          {rounds.map((_, i) => (
            <rect
              key={i}
              x={x(i) - (x(1) - x(0)) / 2}
              y={PAD.t}
              width={x(1) - x(0)}
              height={H - PAD.t - PAD.b}
              fill="transparent"
              onMouseEnter={() => setHover(i)}
              onFocus={() => setHover(i)}
            />
          ))}
        </svg>
        {hover !== null && (
          <div className="tooltip" style={{ left: `${(100 * x(hover)) / W}%` }} role="status">
            <strong>Round {rounds[hover]}</strong>
            {SHOWN.map((k) => {
              const v = report.series[k]?.[hover] ? val(report.series[k][hover]) : null;
              return (
                <span key={k}>
                  <i style={{ background: DESIGN_COLOUR[k] }} /> {report.labels[k]}: {v === null ? "no new-style plans" : m.fmt(v)}
                </span>
              );
            })}
          </div>
        )}
      </div>
      <p className="small muted">Axis: {m.axis}. First seed of the study; the tables average every seed.</p>
    </section>
  );
}
