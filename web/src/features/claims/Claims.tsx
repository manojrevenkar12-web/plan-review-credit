import type { Claim } from "../../data/types";

export function Claims({ claims }: { claims: Claim[] }) {
  if (!claims.length) {
    return (
      <section className="card" aria-labelledby="claims-title">
        <h2 id="claims-title">Claims</h2>
        <p className="muted">The held-out run has not happened yet; these results are from the dev worlds.</p>
      </section>
    );
  }
  const held = claims.filter((c) => c.held).length;
  return (
    <section className="card" aria-labelledby="claims-title">
      <h2 id="claims-title">
        Claims: {held} of {claims.length} held
      </h2>
      <p className="muted small">Written from the dev worlds and committed before the held-out worlds ran once.</p>
      <ul className="claims">
        {claims.map((c) => (
          <li key={c.id} className={c.held ? "" : "is-missed"}>
            <span className="claims__mark">{c.held ? "held" : "missed"}</span>
            <span>
              {c.text}
              <span className="muted small">
                {" "}
                · {c.max !== undefined ? `≤ ${c.max}` : `≥ ${c.min}`}, got {Number(c.value.toPrecision(3))}
              </span>
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}
