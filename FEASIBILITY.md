# FEASIBILITY.md: MapGap AI

Honest read of SPEC.md for one student, 3 weeks, ~30–45 hours total.
Dataset facts below are from memory and **not yet verified**; checking them is Day 1's job.

## Essential (the MVP, from spec §16)
- Real image tiles, real AI predictions, real ground-truth masks, aligned on one grid
- Three features: building coverage, connected-region anomaly, shape irregularity
- v1 weighted risk score (0–100) and tile ranking
- Evaluation: tile IoU, random baseline, single-feature baselines, Error Capture Rate@k
- A small Streamlit app that reads saved results
- README with exact commands, a few core unit tests, a short honest report

## Optional (cut first if behind, roughly in this order)
- Demo video, pitch, public deployment
- Version 2 scoring (tuned weights, logistic regression / random forest)
- Uncertainty feature (needs per-pixel probabilities, which precomputed footprints don't give)
- Instance-level metrics (merged/split/missed buildings)
- Cluster bootstrap confidence intervals (nice to have, adds real credibility if time allows)
- 100+ tiles, a second city, six separate app pages, Plotly polish

## Biggest risks
1. **Time.** The spec is a 3-month plan squeezed into ~40 hours. Data preparation alone
   (download, cut tiles, reproject, align) can take 10–15 hours.
2. **Getting predictions.** Running a pretrained model (e.g. HOT's RAMP/fAIr) means
   TensorFlow setup, matching resolution and preprocessing. Could eat a week.
3. **Alignment and resolution.** Open Cities imagery is drone imagery (a few cm per pixel);
   most building models and Google Open Buildings work at ~50 cm. Mismatched grids or CRS
   quietly ruin every IoU number.
4. **Date gap.** If predictions come from newer imagery than the labels, some "errors" are
   real construction or demolition, not model mistakes. Must be checked and disclosed.
5. **Tiny test set.** With a geographic split, 30–50 tiles leaves maybe 15–25 test tiles.
   Results will be noisy; differences between methods may not be meaningful.

## Simplest credible approach
- **Ground truth:** Open Cities AI Challenge labels for 3–4 separate scenes in one or two cities.
- **Predictions:** use *precomputed* AI footprints (Google Open Buildings, which includes a
  per-building confidence score; Microsoft footprints as backup) for the same areas. This is
  the spec's Fallback A. Running our own model becomes a stretch goal, not Day 3.
- **Tiles:** resample everything to one resolution (~50 cm), cut fixed-size tiles
  (e.g. 256×256 px). Many small tiles beat a few big ones: aim for 150–300.
- **Split:** whole scenes/areas go to either dev or test. Fix v1 weights (spec's 0.35/0.40/0.25
  or equal weights) and the primary metric *before* looking at test results.
- **Evaluation:** Error Capture Rate@k vs 1,000 random orderings, the three single-feature
  rankings, and the oracle. Report Spearman too. Report losses honestly.
- **App:** 3–4 Streamlit pages (explorer + risk breakdown, review queue, evaluation, about).

## Mistakes or unrealistic assumptions in the spec
1. **The tagline vs the features.** All three features measure what the AI *did* predict.
   Buildings the AI missed completely leave no trace, so a tile with many missed buildings looks
   low-coverage and scores *low* risk. MapGap can flag likely merges and messy shapes, but it is
   structurally weak at "finding the buildings AI misses". Say this in the report; it's a strong
   point to discuss, not a failure.
2. **1 − IoU is biased by coverage.** Tiles with only a few small buildings get high 1 − IoU
   from tiny boundary errors, and tiles with no buildings make IoU undefined. "Dense = more error"
   may look reversed for this reason alone. Define empty-tile handling and a minimum building
   area, and report false-negative rate as a secondary metric.
3. **Resolution mismatch lowers IoU everywhere.** Coarse ~50 cm footprints compared with
   detailed drone labels lose points on every edge, which blurs the signal we want to rank.
4. **Weight tuning + geographic split + v2 model on ~50 tiles** is too much statistics for too
   little data. Keep v1 fixed; treat any tuning as exploratory.
5. **Compactness on raster pixels** is distorted by staircase edges, so small regions look
   irregular. Compute it on polygons or use a pixel-aware perimeter, and filter tiny regions.
6. **Tile budget ≠ review time.** Fine as a proxy, but no claim about saved hours (the spec
   already says this; keep it in the report).
7. **The full deliverable list** (6-page app, 3–5 page paper, tests, deployment, video, pitch,
   portfolio) does not fit 30–45 hours alongside data work. Plan to deliver A–E well and treat F
   and deployment as bonuses.
