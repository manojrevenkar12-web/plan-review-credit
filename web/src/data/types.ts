export type Metrics = Record<string, number | null>;
export type Round = {
  round: number;
  k: number;
  auto: number;
  accuracy: number;
  accuracy_A: number | null;
  accuracy_B: number | null;
  false_approvals: number;
  bought: Record<string, number>;
  routed_by: Record<string, number>;
  b_gate_open: boolean;
};
export type Credit = { round: number; wrong: number; shares: Record<string, number>; top_repairs: number; other_repairs: number };
export type Case = { component: string; style: string; image: string; pipeline_said: string; truth: string; shares: Record<string, number> };
export type Claim = { id: string; text: string; held: boolean; value: number; min?: number; max?: number };
export type Report = {
  source: string;
  labels: Record<string, string>;
  summary: Record<string, Metrics>;
  series: Record<string, Round[]>;
  credit: Credit[];
  phases: { phase: string; wrong: number; seg: number; read: number; meas: number }[];
  cases: Case[];
  claims: Claim[];
  shift_round: number;
};
