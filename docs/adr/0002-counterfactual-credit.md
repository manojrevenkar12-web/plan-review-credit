# ADR 0002: Credit by swapping components for the truth

**Status:** accepted

**Context.** When a composite verdict is wrong, the failing component is not obvious: a missed door
breaks travel distance (a measurement fact) and a merged room hides a tag (a reading fact).
Heuristics ("the rule was R3, so blame measurement") get it wrong in exactly those cases.

**Decision.** For a wrong verdict, run the pipeline with every subset of components replaced by the
truth and take each component's Shapley value on "the verdict is right". In production the truth
comes from the reviewer's corrections: the mask they fix, the types they relabel, the dimensions
they measure. The label budget goes to the component with the largest share.

**Consequences.** 2^n reruns per wrong plan (8 for three components); only the cheap steps rerun.
We check the assignment by repair rate: swapping in the top component alone must fix most errors.
