# FINDINGS.md: MapGap AI

The single source of truth for measured results (moved here from the repo root on 2026-11-29).
Every number below is copied from a saved file in `results/metrics/`, named next to it.
Test split = 24 tiles (Accra d41d81 + Dar es Salaam). Primary error = 1 − IoU.

## Summary
**What worked**
- A reproducible pipeline on real data: 48 tiles, 4 scenes, 3 cities; predictions aligned per scene
  (pooled IoU 0.569 → 0.642, `prediction_summary.json`); pre-registered, leak-free evaluation (sections 0, 5).
- The tie rule and bootstrap give honest uncertainty; the re-run of the v1 heuristic in `fitted_evaluation_results.csv`
  reproduces `evaluation_results.csv` exactly (ECR@20% 0.219), so the evaluation code is consistent.

**What did not work**
- **MapGap v1 is not better than random review** (ECR@20% 0.219 vs 0.207; difference +0.012, 95% CI −0.037 to +0.053;
  Spearman ρ = −0.07). On FN rate it is worse than random (0.173 vs 0.207).
- **Fitting did not rescue it.** Tuned weights (all weight on coverage) and logistic regression, trained on
  validation only, were no better than random on test (section 7).
- The hypothesis "denser = more error" was **reversed** in our data: on validation, the logistic regression gave coverage
  a negative coefficient (−1.06), and on test the denser Accra scene had lower error than Dar es Salaam.

**Main reasons (from the examples, section 6)**
- The error measure is contaminated: the worst "error" tiles are often unlabelled real buildings or leftover misalignment,
  not model mistakes. Features from predictions cannot see either.
- Prediction-only features cannot see buildings the model missed entirely.
- Tiny sample (24 test tiles, 2 scenes) and a score that saturates in the out-of-distribution test scene.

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

## 6. Examples: where MapGap was right and wrong (test split, v1; `results/examples/`)
Selection rule fixed in `scripts/analyze_results.py` before looking: top/bottom 3 by risk; "wrong" = lowest error in
the top third by risk, and highest error in the bottom third. Tile lists are in `results/metrics/fitted_models.json`.

| Group | Tiles (risk, 1 − IoU) | What the overlay shows |
|---|---|---|
| Highest risk (`highest_risk.png`) | acc_d41d81 r008_c006 (100, 0.33), r010_c009 (100, 0.54), r011_c007 (100, 0.42) | Very dense Accra blocks; r010_c009 has large unlabelled roof areas |
| Lowest risk (`lowest_risk.png`) | dar r012_c013 (30, 0.46), r007_c004 (21, 0.44), r013_c022 (0, 0.00) | Sparse Dar tiles; two still have high error; r013_c022 has no buildings at all |
| Wrong: high risk, low error (`wrong_high_risk_low_error.png`) | acc_d41d81 r013_c003 (95, 0.25), r010_c005 (97, 0.30), r008_c006 (100, 0.33) | Dense but well predicted: mostly green, thin edge errors. Orange patches are visible but unlabelled roofs |
| Wrong: low risk, high error (`wrong_low_risk_high_error.png`) | dar r025_c010 (37, 0.80), r020_c003 (61, 0.52), r012_c005 (56, 0.48) | r025_c010: the "error" is mostly a large real building predicted by Google but missing from the labels. r012_c005 and r020_c003: orange and red on opposite sides of the same roofs, i.e. leftover misalignment after the per-scene shift |

**Lesson:** in this dataset, high 1 − IoU often reflects **label gaps and registration**, not model failure. A tile-level
error measure built on incomplete labels limits what any prioritisation method can show.

## 7. Fitted variants (validation only, evaluated once on test; `fitted_evaluation_results.csv`, `fitted_spearman.csv`, `fitted_models.json`)
Pre-registered in `config.yaml` (`fitted_models`) and committed before the test evaluation. **These are models fitted to
labelled error outcomes and are not the same kind of method as the hand-set v1 heuristic.**

- **Tuned weights:** grid search (step 0.05) on validation mean ECR picked **coverage 1.0, connected-region 0, shape 0**
  (validation objective 0.267 vs 0.256 for v1 weights, a tiny gain on 24 tiles).
- **Logistic regression (main):** target = high error (1 − IoU ≥ 0.386; 6 of 24 validation tiles), C = 1, balanced.
  Standardised coefficients: coverage −1.06, connected-region +0.50, shape −0.57.
- **Logistic regression (exploratory, + polygon features):** coverage −1.01, connected-region −0.04, shape −0.47,
  log largest outline −0.74, large-outline share +1.16, outline solidity −0.35.

**Test results, ECR@k (1 − IoU):**

| Method | Type | 10% | 20% | 30% | 50% | ρ (95% CI) |
|---|---|---|---|---|---|---|
| Random (1000 seeds) | baseline | 0.123 | 0.207 | 0.334 | 0.502 | n/a |
| v1 heuristic | hand-set | 0.140 | 0.219 | 0.317 | 0.488 | −0.07 (−0.53, 0.43) |
| Tuned weights | fitted | 0.114 | 0.189 | 0.303 | 0.469 | −0.23 (−0.68, 0.28) |
| Logistic regression (main) | fitted | 0.081 | 0.206 | 0.360 | 0.521 | 0.20 (−0.31, 0.66) |
| Logistic regression (exploratory) | fitted | 0.135 | 0.204 | 0.349 | 0.538 | 0.10 (−0.36, 0.53) |

At 20%, differences from random: tuned −0.018 (CI −0.052 to +0.022); LR main −0.001 (CI −0.138 to +0.085);
LR exploratory −0.004 (CI −0.116 to +0.091). **No fitted variant beat random or the v1 heuristic.** The logistic models'
small positive ρ and better ECR at 30–50% are well inside the noise. The tuned weights did *worse* on test than on
validation, which is what overfitting to 24 tiles looks like.

## 8. Limitations
1. **Small sample:** 24 test tiles from 2 scenes; 24 validation tiles from 2 scenes. Bootstrap CIs are tile-level and
   ignore spatial clustering, so true uncertainty is larger.
2. **Incomplete labels:** visible buildings are missing from Open Cities labels (e.g. dar r025_c010, acc_d41d81 r010_c009),
   so "error" partly measures label gaps.
3. **Registration:** one translation per scene leaves residual misalignment on some tiles (e.g. dar r012_c005).
4. **Date and resolution gap:** labels on 2017–2019 drone imagery (3–7 cm); Google v3 from newer ~50 cm satellite imagery.
5. **Ceiling effect:** the test Accra scene is denser than validation; the v1 score saturates (section 4).
6. **Blind to missed buildings:** all features are computed from predictions, so entirely missed buildings leave no signal
   (FN-rate result, section 5).
7. **Tile budget ≠ review time:** no human review time was measured; no claims about time saved.
8. Per-tile IoU for all tiles was viewed during the prediction-quality check before the evaluation design was fixed (section 0).
