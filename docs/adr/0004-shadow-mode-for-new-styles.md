# ADR 0004: Shadow mode for a drafting style the models have not seen

**Status:** accepted

**Context.** A new submitter's CAD export (poche walls, sliding doors, another tag font, a finer
scale) breaks every component at once. Confidence signals do not catch all of it: a wrong scale
makes rooms confidently too big, which approves undersized bedrooms.

**Decision.** Plans in a style outside the training data all go to reviewers. The pipeline still
runs on them in the background; when its verdicts on the last 40 reviewed plans of that style are
as accurate as on validation (minus five points), the style leaves shadow mode. It goes back in if
accuracy drops.

**Consequences.** The new submitter costs reviewer time for a few rounds; no wrong approvals come
from a style the system has not earned.
