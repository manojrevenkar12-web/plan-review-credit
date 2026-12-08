# ADR 0003: Route on margins measured in the extraction's own uncertainty

**Status:** accepted

**Context.** A room measured at 7.05 m² against a 7.0 m² limit is a coin toss if the measurement is
good to ±0.3 m². The code's own tolerance does not know how precise our extraction is, and the
precision differs per drafting style and per fact (door widths are worse than room dimensions).

**Decision.** Each rule's margin is the distance to the limit in units of the larger of the code
tolerance and the residual spread of that style's measurement records. Plans with any margin
below k go to a reviewer. Audits of automatic decisions raise k after a wrong approval.

**Consequences.** Routing gets stricter where measurement is noisy, without a hand-tuned threshold
per rule.
