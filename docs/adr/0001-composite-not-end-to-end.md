# ADR 0001: A composite pipeline, not one model

**Status:** accepted

**Context.** A permit verdict must be explainable rule by rule, and a regulator signs off on the
system, not on a score. One network from image to pass/fail per rule is cheap to train on the
verdicts reviewers already produce, but it cannot say which room failed, it cannot be corrected
fact by fact, and it shifts as a whole when a new drafting style arrives.

**Decision.** Perception (wall/door segmenter, room-tag reader) and measurement produce facts; a
deterministic rule engine turns facts into verdicts. The end-to-end CNN stays in the study as the
baseline the composite has to beat.

**Consequences.** Three components can fail, so we need a way to tell which one did (ADR 0002).
