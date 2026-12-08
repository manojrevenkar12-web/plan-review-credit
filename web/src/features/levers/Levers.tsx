import type { Report } from "../../data/types";
import { fmt, pct } from "../../ui/format";

const ROWS = ["platform", "uniform_labels", "segmenter_labels", "no_style_gate", "margin_only_routing"];

export function Levers({ report }: { report: Report }) {
  const s = report.summary;
  const p = s.platform;
  return (
    <section className="card" aria-labelledby="levers-title">
      <h2 id="levers-title">What each piece is worth</h2>
      <p className="muted small">Each row changes one thing from the platform. The label budget is the same: eight reviewer hours a round.</p>
      <table>
        <thead>
          <tr>
            <th>Design</th>
            <th className="num">Automation</th>
            <th className="num">Wrong approvals /1k</th>
            <th className="num">Reviewer hours /1k</th>
            <th className="num">New style, last 3 rounds</th>
          </tr>
        </thead>
        <tbody>
          {ROWS.map((k) => {
            const m = s[k];
            const worse = (a: number | null, b: number | null, up: boolean) => a !== null && b !== null && (up ? a > b * 1.15 : a < b * 0.97);
            return (
              <tr key={k} className={k === "platform" ? "is-platform" : undefined}>
                <td>{report.labels[k]}</td>
                <td className="num">{pct(m.automation)}</td>
                <td className={`num${k !== "platform" && worse(m.false_approvals_per_1k, p.false_approvals_per_1k, true) ? " is-red" : ""}`}>
                  {fmt(m.false_approvals_per_1k, 1)}
                </td>
                <td className="num">{fmt(m.review_hours_per_1k)}</td>
                <td className={`num${k !== "platform" && worse(m.accuracy_B_last3, p.accuracy_B_last3, false) ? " is-red" : ""}`}>
                  {pct(m.accuracy_B_last3, 1)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}
