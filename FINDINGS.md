# FINDINGS.md: MapGap AI

Running record of what we have actually measured, with the files behind each number.
Status 2026-11-29: the pre-registered prioritisation experiment has been run on the test split (section 5).
**Main result: MapGap v1 did not beat random review.**

## 0. Pre-registered evaluation design (fixed 2026-11-29, before the test experiment)
- Test split only (Accra d41d81 + Dar es Salaam, 24 tiles). Primary error = **1 − IoU**; secondary = FN rate.
- Strategies: random (1000 seeds), coverage only, connected-region only, shape only, MapGap combined, oracle
  (retrospective upper bound). Budgets 10/20/30/50%. Metrics: ECR@k, mean selected error, Precision@k,
  Spearman ρ, 95% tile-level bootstrap CIs (2000 resamples).
- "High error" threshold for Precision@k = 75th percentile of **validation** tile error.
- Honest caveat: per-tile IoU for all 48 tiles was already computed and viewed in the prediction-quality check
  (section 2), before this design was written. The scores, features and design were not changed after that,
  and no ranking result on test tiles had been computed.

## 1. Data and alignment
- 48 tiles (128 m, 0.25 m/px) from 4 Open Cities scenes: Accra a42435 and d41d81, Kampala 4e7c7f,
  Dar es Salaam 0a4c40, 12 random tiles each (`data/processed/tiles.csv`).
- Google Open Buildings polygons are shifted from the drone labels by a different amount in each scene
  (0 to about 3.6 m). One shift per scene, estimated on non-evaluation cells (`data/predictions/scene_shifts.csv`).

## 2. How good are the AI predictions? (`results/metrics/prediction_summary.json`)
- Pooled IoU over 48 tiles: **0.642** after shift correction, 0.569 without. Tile IoU ranges from 0.20 to 0.79.
- Mean FN rate 0.19 (share of labelled building area missed). Mean FP share 0.27 (share of predicted area not in the labels).
- **The labels are incomplete.** Whole blocks of visible roofs are unlabelled, e.g. in `acc_d41d81_r010_c009`
  (`results/examples/prediction_overlays.png`). Part of the measured "error" is label error, not model error.

## 3. Features (`results/metrics/features.csv`, `feature_correlations.csv`)
- Mask-based features overlap heavily with coverage (Spearman 0.59–0.89). Touching footprints merge into
  block-sized regions, so "large region" mostly means "dense".
- Polygon-based features (Google's own outlines) are nearly independent of coverage (|ρ| ≤ 0.17, solidity −0.41).
  Their extremes are mostly genuinely large formal buildings in Dar es Salaam, not merges.
- No uncertainty features: Google provides no per-pixel probabilities.

## 4. Risk score v1 (`results/metrics/risk_scoring_config.json`, `risk_scores.csv`)
- Weights 0.35 coverage / 0.40 large-region share / 0.25 shape irregularity (hand-set, from SPEC.md).
- Normalisation: 5th–95th percentiles of the **validation** tiles only (Accra a42435 + Kampala, 24 tiles).
  Test = Accra d41d81 + Dar es Salaam (24 tiles), at least 3.9 km from any validation tile.

### Limitation: ceiling effect on the test split (decided not to change the method)
The test Accra scene (d41d81) is **out of distribution**: it is denser than anything in validation.

| Component | Validation 95th pct (upper bound) | Test tiles above it | of which d41d81 |
|---|---|---|---|
| Coverage | 0.531 | 8 / 24 | 8 / 12 |
| Large-region share | 0.710 | 6 / 24 | 5 / 12 |
| Shape irregularity | 0.672 | 9 / 24 | 8 / 12 |

Values above the bound are clipped to 1, so the score **saturates**: median score is 96.4 for d41d81
(vs 82.5 and 36.4 for the validation scenes), and **3 test tiles score exactly 100** and cannot be told apart.
We keep the method as fitted (no change after seeing test data) and report this as a limitation.

**Tie rule:** tied tiles are evaluated with the expected value over a random order of the tied group
(`mapgap.prioritization.selection_weights`), so tie order cannot help or hurt MapGap. Tile-ID order is display only.

**Planned post hoc check (not the primary result):** once the main results are locked, rerun with 1st–99th
percentile bounds as a sensitivity analysis, clearly labelled "post hoc, not the primary result".

## 5. Prioritisation experiment: main result (test split, 24 tiles; `results/metrics/evaluation_results.csv`)

**Primary metric, tile error = 1 − IoU. Error Capture Rate@k (expected value over ties):**

| Strategy | 10% (3 tiles) | 20% (5) | 30% (8) | 50% (12) |
|---|---|---|---|---|
| Random (mean of 1000 seeds) | 0.123 | 0.207 | 0.334 | 0.502 |
| Coverage only | 0.115 | 0.200 | 0.303 | 0.469 |
| Connected-region only | 0.148 | 0.231 | 0.341 | 0.481 |
| Shape only | 0.145 | 0.227 | 0.329 | 0.488 |
| **MapGap combined** | **0.140** | **0.219** | **0.317** | **0.488** |
| Oracle (retrospective upper bound) | 0.201 | 0.304 | 0.450 | 0.624 |

- At 20%, MapGap captures 0.219 (95% bootstrap CI 0.171–0.262) vs 0.207 for random:
  difference **+0.012 (CI −0.037 to +0.053)**, which is not distinguishable from zero. At 30% and 50% it is below random.
- MapGap vs coverage only at 20%: +0.019 (CI 0.000 to +0.045), a borderline and tiny edge.
- Spearman ρ between risk score and 1 − IoU: **−0.07 (CI −0.53 to 0.43)**. Single features: coverage −0.19,
  connected-region 0.06, shape 0.01. All CIs include zero.
- Precision@20% (high error = 1 − IoU ≥ 0.386, the validation 75th percentile): MapGap 0.4, coverage 0.4,
  connected-region 0.6, shape 0.6, oracle 1.0.
- Even the oracle reaches only 0.304 at 20%: error is spread fairly evenly across tiles, so there is limited room
  for any ranking to help on these 24 tiles.

**Secondary metric, FN rate:** every strategy is **worse** than random (MapGap 0.173 vs 0.207 at 20%; ρ = −0.31,
CI −0.69 to 0.19). Dense, high-scoring tiles have the *lowest* share of missed building area. This matches the
design concern in FEASIBILITY.md: features computed from predictions cannot see buildings the model missed entirely.

**Why (observed, not proven):** the two test scenes pull in opposite directions. Accra d41d81 is dense
(mean score 89.7) but has lower error (mean 1 − IoU 0.347). Dar es Salaam is sparser (mean score 51.3) but has higher
error (0.421; FN rate 0.241 vs 0.163). The score mostly tracks density, and density did not track error here.

**Caveats:** 24 tiles from 2 scenes; tile-level bootstrap ignores spatial clustering, so the real uncertainty is
larger than these CIs; labels miss buildings (section 2); score saturation in d41d81 (section 4).
Figures: `results/figures/capture_curve.png`, `bar_chart_20pct.png`, `risk_vs_error.png`, `error_by_coverage.png`.
