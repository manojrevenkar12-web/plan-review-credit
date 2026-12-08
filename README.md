# plan-review-credit

**When a composite AI system gets a building plan wrong, which part got it wrong?** Permit review
chains a vision model that reads walls and doors, a reader for room tags, a measurer that turns
pixels into metres, and the building code. A wrong verdict could come from any of them, and the fix
(more masks, more tags, a recalibrated scale) depends on which. This repo answers that with
counterfactuals: rerun the pipeline with each set of components swapped for the truth, and give each
component its Shapley share of the error. The reviewers' label budget then goes where the errors
come from.

On held-out worlds 101, 102, 103, 104 (12 rounds of 250 submissions, a new drafting style from round 5), swapping in the
component that credit assignment blamed fixed **81%** of wrong verdicts on its own;
swapping in one of the others fixed 14%. The platform made **2.0 wrong approvals per
1,000 plans** against 14.0 for the first deployment and 3.5 for an end-to-end CNN, and got
the new drafting style right **85.6%** of the time by the last three rounds, against
20.0% for the first deployment. It decided 23% of plans without a reviewer and needed
564 reviewer hours per 1,000 plans against 667 for reviewing everything (15%
less, counting audits and labels). That automation is modest: most plans sit close to a limit the
measurement cannot settle. **12/13** pre-registered claims held.

![Console](docs/screenshots/overview.png)

## Results

### Scoreboard

| | Reviewers only | End-to-end CNN | First deployment | Platform |
|---|--:|--:|--:|--:|
| Plans decided without a reviewer | 0% | 1% | 25% | 23% |
| Wrong approvals per 1,000 plans | 0.0 | 3.5 | 14.0 | 2.0 |
| Wrong rejections per 1,000 plans | 0.0 | 0.0 | 26.0 | 1.5 |
| Reviewer hours per 1,000 plans (reviews, audits, labels) | 667 | 660 | 516 | 564 |
| Verdict right on every rule, all plans | – | 35.6% | 65.0% | 80.8% |
| … on the new drafting style, after it arrives | – | 34.0% | 20.6% | 72.1% |
| … on the new style, last three rounds | – | 33.5% | 20.0% | 85.6% |
| Wrong approvals per 1,000 if nothing were routed | – | 607.9 | 50.2 | 36.3 |

**The four designs**

* **Reviewers only**: every plan gets a 40-minute check, as today.
* **End-to-end CNN**: one network from plan image to pass/fail per rule, retrained every round on
  every verdict reviewers produce. It routes a plan to a reviewer when any rule's probability is near
  0.5.
* **First deployment**: the composite pipeline as first trained on 240 labelled plans, routed on rule
  margins, never retrained.
* **Platform**: the composite pipeline; routes on rule margins measured in the extraction's own
  uncertainty, on model confidence and on a consistency check (a room no door reaches); keeps a new
  drafting style in shadow mode until it earns trust; spends eight reviewer hours a round on labels
  chosen by credit assignment, and retrains.

### Who got it wrong

Blame shares for the platform's wrong verdicts (Shapley values over the segmenter, tag reader and
measurement; every wrong verdict in the round, routed or not):

| Phase | Wrong verdicts | Segmenter | Tag reader | Measurement |
|---|--:|--:|--:|--:|
| Before the new style (rounds 1–4) | 160 | 41% | 7% | 52% |
| First round with it (round 5) | 111 | 44% | 12% | 44% |
| Rounds 6–12 | 462 | 41% | 8% | 51% |

### Three wrong verdicts, three different culprits

Left to right: the submitted plan, walls (navy) and doors (red) as the segmenter saw them, and the
truth. From dev world 1 with the starting models.

**Segmenter** (style A): the pipeline said _R4: bedroom travel 19.58 vs 18.0; R6: 113 m2 with 1 exit_; the truth is _R1: bedroom area 5.65 vs 7.0; R4: bedroom travel 19.73 vs 18.0; R6: 112 m2 with 1 exit_. Swapping in the true segmenter alone fixes the verdict.

![seg](docs/cases/seg.png)

**Tag reader** (style B): the pipeline said _R3: door 0 clear width 0.70 m_; the truth is _R3: door 3 clear width 0.59 m; R5: bathroom opens into kitchen_. Swapping in the true tag reader alone fixes the verdict.

![read](docs/cases/read.png)

**Measurement** (style A): the pipeline said _R5: bathroom opens into kitchen_; the truth is _R5: bathroom opens into kitchen; R6: 111 m2 with 1 exit_. Swapping in the true measurement alone fixes the verdict.

![meas](docs/cases/meas.png)

### What each piece is worth

| Changed from the platform | Automation | Wrong approvals /1k | Reviewer hours /1k | New style, last 3 rounds |
|---|--:|--:|--:|--:|
| **Platform** | 23% | 2.0 | 564 | 85.6% |
| Labels split evenly | 20% | 1.8 | 580 | 82.9% |
| All labels to the vision model | 21% | 3.3 | 575 | 63.9% |
| No shadow mode for new styles | 25% | 2.4 | 551 | 85.6% |
| Route on rule margins only | 16% | 2.2 | 606 | 84.3% |

* **Credit assignment is right about the culprit; spending on it is not clearly better than an
  even split.** Labels chosen by credit and labels split evenly across masks, tags and measurements
  reached close new-style accuracy (85.6% and 82.9%), a gap smaller than one world's
  spread. The even split happens to buy each kind of label every round, which is what the new style
  needed. The difference shows against the obvious instinct:
* **More vision labels alone do not fix a new submitter.** Spending every label on masks left
  new-style accuracy at 63.9%: the new style's finer scale is a measurement problem, and no
  number of masks recalibrates a scale.
* **Learning the new style cost the old one.** After round 5 the platform's accuracy on the original
  style fell by about 5 points as the small segmenter fine-tuned on new-style masks; the
  first deployment, which never retrains, kept its old accuracy and got the new style wrong.
* **Routing on model confidence and the shadow mode carry the safety.** The platform's own verdicts,
  applied to every plan, would have approved 36.3 non-compliant plans per 1,000.
* **The end-to-end CNN is safe only because it hands almost everything to a reviewer.** It gets
  about a third of plans right on every rule and decides almost none alone, so its wrong approvals
  depend on the few it does decide. On dev that was up to 36 per 1,000 in one world; on held-out it
  stayed low, and the claim that it makes five times the platform's wrong approvals missed.

### Claims

| | Claim | Needed | Got |
|---|---|--:|--:|
| held | Swapping in the component credit assignment blames fixes at least 75% of wrong verdicts on its own | ≥ 0.75 | 0.814 |
| held | That is at least 50 points more than swapping in one of the other components | ≥ 0.5 | 0.673 |
| held | The platform makes at most 2.5 wrong approvals per 1,000 plans | ≤ 2.5 | 2 |
| held | At most half the wrong approvals of the first deployment | ≤ 0.5 | 0.143 |
| held | The first deployment wrongly rejects at least 20 plans per 1,000 once the new style arrives | ≥ 20 | 26 |
| held | Without routing, the platform's own verdicts would approve at least 20 non-compliant plans per 1,000 | ≥ 20 | 36.3 |
| **missed** | The end-to-end CNN makes at least 5x the platform's wrong approvals | ≥ 5 | 1.75 |
| held | Verdicts on the new style are right at least 82% of the time in the last three rounds | ≥ 0.82 | 0.856 |
| held | The platform gets back to its pre-shift accuracy on the new style in at least 3 of 4 worlds | ≥ 0.75 | 1 |
| held | Spending every label on the vision model leaves new-style accuracy at 75% or below | ≤ 0.75 | 0.639 |
| held | Credit-guided labels do at least as well as an even split on the new style (within 2 points) | ≥ -0.02 | 0.0272 |
| held | The platform needs at most 90% of the reviewer hours of reviewing everything | ≤ 0.9 | 0.846 |
| held | Learning the new style costs the old style at most 12 points of accuracy | ≥ -0.12 | -0.0453 |

## How it works

```
 plan image ──► segmenter (U-Net) ──► walls / doors ──► layout: rooms, doors, exits
                                                          │
                     tag reader (CNN) ◄── room centres ───┤
                                                          ▼
                       measurer (per-style scale, offset) ──► facts: areas, widths, travel, exits
                                                                        │
                                              building code (exact rules) ──► verdict + margins
                                                                        │
     route to a reviewer if: a margin is inside measurement uncertainty · the segmenter or reader is unsure
                             · a room has no door · the drafting style is in shadow mode
                                                                        │
     reviewer verdict + corrections ──► counterfactual credit (2^3 reruns) ──► label the blamed component
                                                                        │
                          retrain segmenter / reader, refit calibration on the golden plans
```

| Path | What it is |
|---|---|
| `src/prc/world/plans.py` | Plans drawn in metres, rasterised in two drafting styles; the truth the lab keeps |
| `src/prc/perception/models.py` | U-Net segmenter, tag reader, end-to-end verdict CNN (PyTorch, deterministic) |
| `src/prc/measure/facts.py` | Rooms, doors, exits and travel distances from a mask; per-style measurement |
| `src/prc/rules/engine.py` | The building code (`configs/code.json`) as exact rules with signed margins |
| `src/prc/pipeline.py` | The composite pipeline, with any component swappable for its oracle |
| `src/prc/credit/shapley.py` | Counterfactual credit assignment |
| `src/prc/lab/` | Rounds, routing, audits, label buying, retraining, scoring, dev and locked held-out runs |
| `src/prc/service/` | Review API: verdicts, route reasons, and blame from a reviewer's corrections |
| `deploy/monitoring` | Prometheus rules (automation collapse, blame shift) with promtool tests |
| `web/` | Console: hours, rounds, blame by round, the three cases, levers, claims |

## The API

```
POST /v1/plans/review                  {plan_id, style, image_png_b64}
  -> decision (approve | reject | review), route_reasons, rules (pass, margin), findings, facts, confidence
POST /v1/plans/{plan_id}/corrections   {mask_png_b64?, types?, rooms?, doors?, exits?}
  -> verdict_was_wrong, shares per corrected component, label_next
GET  /v1/label-queue                   plans waiting for each kind of label
GET  /metrics                          prc_decisions_total, prc_blame_total
```

The corrections endpoint is the production form of the lab's oracle: whatever the reviewer corrects
becomes the truth for that component, and the Shapley arithmetic is the same.

## Limits: what is simulated

* **The plans are synthetic.** Rectangular rooms from recursive splits, six room types, doors on
  shared walls, a 128-pixel raster with clutter (furniture, wet-room hatching, dimension lines,
  noise). Real plans have curved walls, stairs, multiple floors, text in many fonts and scanned skew.
* **The code is six rules, not a building code.** Real codes have hundreds of clauses, exceptions
  and cross-references; reading them is a language problem this repo does not attempt.
* **The new drafting style is one style.** Poche walls, sliding doors, another tag font and a finer
  scale arrive together, at a fixed round.
* **The truth comes free in the lab.** Credit uses oracle swaps; in production it uses the
  reviewer's corrections, which cost the minutes charged in `configs/lab.json` and can themselves be
  wrong.
* **No VLM and no LLM.** The posting's example pipeline includes VLM reasoning; here the reasoning
  step is the exact rule engine. A VLM would be one more component with an oracle, and the credit
  arithmetic would not change.
* **Small CPU models.** The segmenter is a three-level U-Net trained on CPU; the comparison between
  designs, not the absolute accuracy, is the point.
* **Four worlds is a small sample.** One world retrained on a different runner moved wrong
  approvals from 1.3 to 2.7 per 1,000. Read the per-world tables before trusting a gap smaller than that.

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q                                   # world, rules, measurement, credit, pipeline, API
cd src && python -m prc.cli dev             # every design on the dev worlds (about an hour on 2 cores)
python -m prc.cli readme                    # this README, docs/cases, console data
python -m prc.cli train                     # model bundle for the API
uvicorn prc.service.app:create_app --factory --port 8080
cd ../web && npm ci && npm run dev          # the console
```

Dev results reproduce byte for byte on the machine that produced them (hash `20bb82aa46ea2c9c`,
`prc.cli reproduce --strict`). Across CPUs they may not: torch kernels can round differently, and
twelve rounds of training amplify it. CI retrains dev world 1 from scratch on a GitHub runner, logs
the runner's CPU, fails only if the pipeline breaks, and writes every moved metric and every claim
to the job summary. Of the first two CI runs (8 Dec 2026), one matched dev.json exactly. The other
drifted: world 1's platform automated 28% instead of 24% and made 2.7 wrong approvals per 1,000
instead of 1.3, and four of the 13 claims would have failed on that one world. That is the spread a
single world carries, and why claims are judged on the mean of four. Held-out worlds
ran once, after the claims were committed; see `docs/HELDOUT_LOG.md`.
