export const fmt = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined ? "–" : v.toLocaleString("en-GB", { maximumFractionDigits: digits, minimumFractionDigits: digits });
export const pct = (v: number | null | undefined, digits = 0) => (v === null || v === undefined ? "–" : `${(100 * v).toFixed(digits)}%`);
export const DESIGN_COLOUR: Record<string, string> = {
  platform: "var(--platform)",
  first_deployment: "var(--first)",
  end_to_end: "var(--e2e)",
  human_only: "var(--human)",
};
export const COMPONENTS = [
  { key: "seg", name: "Segmenter", colour: "var(--seg)" },
  { key: "read", name: "Tag reader", colour: "var(--read)" },
  { key: "meas", name: "Measurement", colour: "var(--meas)" },
] as const;
