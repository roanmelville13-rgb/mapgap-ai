# MapGap AI: Can Features of AI Building Maps Tell Reviewers Where to Look First?

Lucas · MYP 10 Personal Project · November 2026

_Every number in this paper is copied from a saved file in `results/metrics/` (named next to the number or
table) and matches `results/FINDINGS.md`. Sources are listed in `research/references.md`._

## Abstract

AI models now produce building maps for whole continents, but they make mistakes and people cannot check every
area. MapGap AI tests a simple idea: use features measured from the AI predictions themselves (how much of a tile
is predicted as building, how much of it sits in large merged regions, and how irregular the outlines are) to
give each 128 m × 128 m tile a 0–100 *review priority*, so reviewers check the riskiest tiles first. We used
Google Open Buildings v3 predictions and Open Cities AI Challenge drone labels for 48 tiles from four scenes in
Accra, Kampala and Dar es Salaam, with a split by scene and an evaluation plan fixed before testing. On the 24
held-out test tiles, reviewing the top 20% of tiles by MapGap found 21.9% of the total tile error (1 − IoU),
compared with 20.7% for random review. The difference, +0.012 (95% CI −0.037 to +0.053), is not distinguishable
from zero, and the rank correlation between score and error was −0.07. On missed buildings (false-negative rate)
MapGap did worse than random (17.3% vs 20.7%). Weights tuned on the validation scenes and two logistic
regressions did not do better either. Looking at individual tiles suggests why: much of the measured "error"
comes from buildings missing in the labels and from leftover misalignment, which no prediction-only feature can
see, and in our data denser tiles had *lower* error, not higher. The answer to our research question is
therefore "no, not with these features on this data". We report this negative result, its causes and its
limits.

## 1. Introduction

Maps of buildings are used to plan disaster response, vaccination campaigns and infrastructure. Volunteers in
OpenStreetMap have drawn many of these maps by hand, often through organised humanitarian mapping projects
(Herfort et al., 2021). Deep-learning models can now detect buildings from satellite images over very large
areas, for example Google's Open Buildings dataset for Africa (Sirko et al., 2021). These AI maps are fast and
cheap, but they are not perfect: they miss buildings, merge neighbouring roofs into one shape, and sometimes
mark things that are not buildings.

Checking an AI map by hand takes time, so a reviewer with limited time has to choose where to look. If some
property of the AI output could warn us that a tile is probably wrong, reviewers could start there. MapGap AI is
a small research prototype that tests this. It does not build or train a building detector. It takes existing
predictions, measures a few geometric features, combines them into a review-priority score, and then checks
against manual labels whether that score really finds more error than random review.

## 2. Related work

**Large-scale building detection.** Public datasets and challenges such as SpaceNet (Van Etten et al., 2018)
and the Open Cities AI Challenge (GFDRR, DrivenData and Azavea, 2020) made it possible to train and compare
building segmentation models on satellite and drone imagery. Google's Open Buildings project applied such a
model across Africa and published building outlines with a confidence score for each building (Sirko et al.,
2021; Google Research, n.d.). Our study uses these published outlines as the "AI predictions".

**Estimating segmentation quality without ground truth.** In medical imaging, researchers have trained models
to predict how good a segmentation is when no ground truth is available. Kohlberger et al. (2012) learned to
predict segmentation error from features of the segmentation itself, and Robinson et al. (2018) trained a
network to predict the quality of cardiac image segmentations in real time. MapGap follows the same idea, but
with a few hand-made features and no training data, because the goal is a simple, explainable method.

**Uncertainty and choosing what humans look at.** Model uncertainty is another possible warning signal
(Kendall & Gal, 2017), but it needs access to the model or its probability outputs, which Open Buildings does not
provide at pixel level. Active learning chooses which examples a human should label next to improve a model
(Settles, 2009). MapGap's aim is related but different: it chooses which *predictions* a human should *check*.

**Noisy labels in aerial imagery.** Mnih and Hinton (2012) showed that building and road labels taken from
maps contain two typical kinds of noise: objects that are missing from the labels, and labels that are shifted
relative to the image. Both kinds of noise turned out to be central to our results (Section 7).

## 3. Research question

> Can characteristics of AI-generated building predictions identify image tiles with higher mapping error, and
> prioritise human review better than random review and single-feature baselines?

Our hypothesis, fixed before testing, was that tiles with high predicted building coverage, large merged
regions and irregular outlines would have more error, so a combined score would find more error within a fixed
review budget than random selection.

## 4. Data

**Ground truth.** We used Tier 1 of the Open Cities AI Challenge dataset: drone images with manually drawn
building outlines from African cities (GFDRR, DrivenData and Azavea, 2020), read from its public mirror. We took
four scenes: Accra a42435 (imaged 2018-10-06), Accra d41d81 (2019-07-07), Kampala 4e7c7f (2018-09-17) and Dar es
Salaam 0a4c40 (2017-11-01). From each scene we drew 12 random 128 m × 128 m tiles (fixed random seed),
resampled to 0.25 m per pixel (512 × 512 pixels), giving 48 tiles (`data/processed/tiles.csv`). Imagery is
CC BY 4.0 (the Dar es Salaam imagery is ODbL) and labels are ODbL.

**AI predictions.** We used Google Open Buildings v3 polygons (Sirko et al., 2021; Google Research, n.d.),
converted to a building mask per tile. They give a confidence value per building but no per-pixel probability
maps, so we did not use uncertainty features.

**Alignment.** The Google outlines were shifted relative to the drone labels by a different amount in each
scene. We estimated one shift per scene on separate grid cells that are not used in the evaluation, and applied
it to all tiles of that scene (`data/predictions/scene_shifts.csv`; the largest single-axis shift was 3.5 m, in
Accra a42435 and in Dar es Salaam).

**How good are the predictions?** Pooled over all 48 tiles, IoU between predictions and labels was 0.642 after
the shift correction and 0.569 before it (`prediction_summary.json`). Tile IoU ranged from 0.20 to 0.79
for tiles with buildings (one tile has no buildings in either mask and counts as IoU = 1). The mean
false-negative rate was 0.188 and the mean share of predicted area not in the labels was 0.270.

**Split.** We split by scene, never by tile: *validation* = Accra a42435 + Kampala (24 tiles), used to fit the
score's normalisation; *test* = Accra d41d81 + Dar es Salaam (24 tiles), used once for the final evaluation.
The closest validation and test tiles are 3,976 m apart (`data/processed/split.csv`).

## 5. Method: the MapGap review-priority score

### 5.1 Features (from predictions only)
Ground truth is never used to compute features or scores. For each tile we measured:
- **Building coverage:** predicted building pixels ÷ valid pixels. This is a share of area, not a count of
  buildings.
- **Connected-region feature:** the share of predicted building area that sits in connected regions more than
  five times larger than the tile's median region. Large regions often mean neighbouring roofs merged into one
  shape. A connected region is a "predicted region", not necessarily one building.
- **Shape irregularity:** 1 − the area-weighted mean compactness of the predicted regions, where compactness
  is 4π·area ÷ perimeter², the Polsby–Popper measure (Polsby & Popper, 1991). It is 0 for a circle and close to 1
  for very jagged shapes.

### 5.2 Scoring algorithm
Each feature is scaled to 0–1 between its 5th and 95th percentile **on the validation tiles only**; values
outside this range are clipped. The score is

  Review priority = 100 × (0.35 × coverage + 0.40 × connected-region + 0.25 × shape irregularity)

using the scaled values. The weights were set by hand before any results were seen, not fitted to error data
(`risk_scoring_config.json`). The score is a *ranking for review*, not a probability: "80" does not mean an
80% chance of error. For each tile the app shows how many of the points came from each feature, with a sentence
that quotes the measured values.

### 5.3 Experimental design (fixed and committed before testing)
- **Error measure (primary):** tile error = 1 − IoU between prediction and labels, where IoU (intersection over
  union) is the standard overlap measure for segmentation (Everingham et al., 2010). **Secondary:**
  false-negative (FN) rate, the share of labelled building pixels that the prediction missed.
- **Review budgets:** 10%, 20%, 30% and 50% of the 24 test tiles (3, 5, 8 and 12 tiles).
- **Error Capture Rate@k (ECR@k):** sum of the error in the k reviewed tiles ÷ total error of all test tiles.
  Random review finds about k% on average.
- **Strategies compared:** random review (mean over 1000 random orders), ranking by each single feature, the
  combined MapGap score, and an *oracle* that ranks by the true error (an upper bound that is impossible in
  practice).
- **Other measures:** mean error of the reviewed tiles; Precision@k, the share of reviewed tiles with error at
  or above the validation 75th percentile (1 − IoU ≥ 0.386); Spearman rank correlation ρ between score and
  error.
- **Uncertainty:** 95% confidence intervals from a tile-level bootstrap with 2000 resamples (Efron &
  Tibshirani, 1993).
- **Ties:** three test tiles score exactly 100. Tied tiles are counted with the expected value over a random
  order of the tied group, so the tie order cannot help or hurt any method.

One honest caveat: per-tile IoU for all 48 tiles had already been computed and looked at during the
prediction-quality check (Section 4), before this design was written down. The features, score and design were
not changed after that, and no ranking results on the test tiles had been computed.

## 6. Results

### 6.1 Main result: MapGap is not better than random review

**Table 1.** Error Capture Rate on the 24 test tiles, tile error = 1 − IoU (`evaluation_results.csv`,
`random_baseline.csv`).

| Strategy | 10% (3 tiles) | 20% (5) | 30% (8) | 50% (12) |
|---|---|---|---|---|
| Random review (mean of 1000) | 0.123 | 0.207 | 0.334 | 0.502 |
| Coverage only | 0.115 | 0.200 | 0.303 | 0.469 |
| Connected-region only | 0.148 | 0.231 | 0.341 | 0.481 |
| Shape only | 0.145 | 0.227 | 0.329 | 0.488 |
| **MapGap combined** | **0.140** | **0.219** | **0.317** | **0.488** |
| Oracle (upper bound) | 0.201 | 0.304 | 0.450 | 0.624 |

At the 20% budget MapGap captured 0.219 of the total error (95% CI 0.171 to 0.262) against 0.207 for random
review. The difference is +0.012 with a 95% CI of −0.037 to +0.053, so it is **not distinguishable from zero**.
At 30% and 50% MapGap was slightly below random. Compared with coverage alone, MapGap was +0.019 better at 20%
(CI 0.000 to +0.045), a very small and borderline difference. The Spearman correlation between the MapGap score
and tile error was ρ = −0.07 (95% CI −0.53 to 0.43); for the single features it was −0.19 (coverage), 0.06
(connected-region) and 0.01 (shape), and every interval includes zero (`spearman.csv`). Precision@20% was 0.4
for MapGap and for coverage, 0.6 for connected-region and for shape, and 1.0 for the oracle.

![Figure 1](../results/figures/capture_curve.png)

**Figure 1.** Share of total error found as more test tiles are reviewed: left, tile error (1 − IoU); right,
false-negative rate. The grey band is the 5–95% range of 1000 random review orders and the dashed black line is
the oracle. On the left, MapGap and every single feature stay close to the random mean; on the right, they run
along the lower edge of the random band.

Even the oracle found only 0.304 of the error at 20%. Error was spread fairly evenly across the 24 tiles, so
there was limited room for any ranking to help.

### 6.2 Missed buildings: worse than random

With FN rate as the error measure, every strategy was worse than random. At 20%, MapGap found 0.173 of the
missed building area against 0.207 for random (difference −0.034, CI −0.069 to +0.001), and coverage alone found
0.158 (CI of the difference −0.076 to −0.007, i.e. reliably worse). The correlation between score and FN rate
was ρ = −0.31 (CI −0.69 to 0.19). Tiles with dense predictions were the tiles where the least building area was
missed.

### 6.3 Why: the two test scenes pull in opposite directions

![Figure 2](../results/figures/risk_vs_error.png)

**Figure 2.** MapGap score against tile error for the 24 test tiles, coloured by scene.

Accra d41d81 is the denser scene: mean score 89.7, but mean tile error only 0.347. Dar es Salaam is sparser:
mean score 51.3, but higher error, 0.421, and a higher FN rate (0.241 vs 0.163) (`risk_scores.csv`,
`tile_metrics.csv`). The score mostly measures density, and on this data density did not go with error. The
features also overlap: across all 48 tiles, coverage has a Spearman correlation of 0.59 with the
connected-region feature and 0.74 with shape irregularity (`feature_correlations.csv`), because touching roofs
merge into block-sized regions with jagged outlines.

The score also **saturated** in the test scene. Accra d41d81 is denser than any validation tile: 8 of its 12
tiles are above the validation 95th percentile for coverage and 8 for shape irregularity. Clipped values make its
median score 96.4, and three tiles score exactly 100, so the score cannot separate them. We did not change the
method after seeing this.

### 6.4 Examples where MapGap was wrong

We picked examples with a rule fixed before looking (`scripts/analyze_results.py`): "high priority but low
error" is the lowest-error tile in the top third by score, and so on.
- *High priority, low error:* dense Accra d41d81 tiles such as r013_c003 (score 95, error 0.25). The overlay is
  mostly correct, with thin errors at roof edges.
- *Low priority, high error:* Dar es Salaam r025_c010 (score 37, error 0.80). Most of the "error" is a large,
  clearly visible building that Google predicted correctly but that is **missing from the labels**. In r012_c005
  and r020_c003, false positives and false negatives sit on opposite sides of the same roofs, which means the
  outlines are still slightly misaligned after the per-scene shift.

![Figure 3](../results/examples/wrong_low_risk_high_error.png)

**Figure 3.** Tiles MapGap ranked low but that have high measured error. Green = prediction and label agree,
orange = predicted but not labelled, red = labelled but not predicted.

### 6.5 Separate analysis: fitted variants

To check whether better weights would help, we fitted three variants on the **validation tiles only** and
evaluated each **once** on test (the plan was committed before the test run). These are fitted to error data,
so they are a different kind of method from the hand-set score above and do not replace it.

**Table 2.** Fitted variants on the test tiles, 1 − IoU (`fitted_evaluation_results.csv`, `fitted_spearman.csv`).

| Method | 10% | 20% | 30% | 50% | ρ (95% CI) |
|---|---|---|---|---|---|
| Random review | 0.123 | 0.207 | 0.334 | 0.502 | n/a |
| MapGap v1 (hand-set) | 0.140 | 0.219 | 0.317 | 0.488 | −0.07 (−0.53, 0.43) |
| Tuned weights | 0.114 | 0.189 | 0.303 | 0.469 | −0.23 (−0.68, 0.28) |
| Logistic regression, 3 features | 0.081 | 0.206 | 0.360 | 0.521 | 0.20 (−0.31, 0.66) |
| Logistic regression + outline features | 0.135 | 0.204 | 0.349 | 0.538 | 0.10 (−0.36, 0.53) |

The weight search put all weight on coverage and improved the validation objective only from 0.256 to 0.267,
then did worse on test, which is what overfitting to 24 tiles looks like. The logistic regression, trained to
predict "high error" tiles, gave coverage a **negative** coefficient (−1.06 on standardised features,
`fitted_models.json`): on the validation scenes too, denser tiles had less error, the opposite of our
hypothesis. No fitted variant was reliably better than random at any budget; at 20% the differences from random
were −0.018 (tuned), −0.001 and −0.004 (the two regressions), all with intervals that include zero.

## 7. Discussion

Our answer to the research question is **no**: on this data, simple features of the AI predictions did not
find more error than random review, and fitting the weights did not change that. We think there are three main
reasons.

1. **The error measure is partly measuring the labels.** The worst "errors" were often real buildings missing
   from the labels or small misalignments between two sources of imagery, the two kinds of label noise described
   by Mnih and Hinton (2012). A feature computed from the predictions cannot know what the labels are missing.
   This also means that some of the tiles a reviewer would really want to fix may be scored as "correct".
2. **Prediction-only features cannot see what is not predicted.** A building the model missed completely leaves
   no shape, no region and no coverage behind. This is why the FN-rate result was the weakest of all.
3. **Density is not the same as difficulty.** We expected dense, merged predictions to be the most error-prone.
   In our scenes the dense Accra tiles were predicted relatively well, and sparse Dar es Salaam tiles with large
   formal buildings and label gaps had more error. Because all three features follow density, the combined score
   could not do better than density alone.

A positive outcome is that the pipeline itself works and is reproducible: real data, alignment correction, a
scene-level split, an evaluation plan written before testing, a tie rule that cannot favour MapGap, and
confidence intervals. The re-run of the v1 score in the fitted-variant script reproduced the main result exactly
(0.219 at 20%), which is a useful check that the evaluation code is consistent. These methods could be reused to
test better features.

## 8. Limitations

- **Small sample:** 24 test tiles from 2 scenes (and 24 validation tiles from 2 scenes). The bootstrap resamples
  tiles and ignores that tiles from the same scene are similar, so the real uncertainty is larger than our
  intervals.
- **Incomplete labels:** visible buildings are missing from the Open Cities labels (e.g. Dar es Salaam r025_c010,
  Accra d41d81 r010_c009), so "error" partly measures label gaps.
- **Registration:** one shift per scene leaves some misalignment on individual tiles (e.g. Dar es Salaam
  r012_c005).
- **Different dates and sensors:** the labels were drawn on 2017–2019 drone imagery, while Google's predictions
  come from newer satellite imagery, so some differences are real changes on the ground.
- **Ceiling effect / out-of-distribution test scene:** normalisation bounds were fitted on validation scenes
  (Accra a42435, Kampala). The test scene Accra d41d81 is denser than any validation tile, so its scores
  saturate (median 96.4; 3 test tiles score exactly 100). We kept the method as fitted. A 1st–99th percentile
  version is planned only as a separate, clearly labelled post hoc sensitivity check and has not been run.
- **Budget in tiles, not time:** we counted tiles reviewed, not human review time, so we make no claim about time
  saved.
- **IoU seen before the plan:** per-tile IoU was viewed during the data-quality check before the evaluation design
  was fixed (Section 5.3).

## 9. Ethical considerations

MapGap only suggests where a human should look; it never edits a map or submits changes to OpenStreetMap. The
score describes image tiles, not people or households, and we make no claims about population or aid needs. A
building missing from a label or a prediction is not missing in reality, and treating map gaps as empty land
could cause real harm in planning, so we stress that the score is a review priority and not a verified error.
The app is clearly labelled as an experimental student prototype. We respected the data licences and do not store
the imagery or labels in the code repository.

## 10. Future work

- Run the planned 1st–99th percentile sensitivity check, labelled post hoc.
- Use cleaner ground truth (for example, a small set of tiles where we fix label gaps by hand) so that "error"
  measures model mistakes and not label mistakes.
- Add signals that can hint at missed buildings, such as image features in areas with no predictions, or the
  per-building confidence that Open Buildings already provides.
- Test on more scenes and cities, with spatial (block) bootstrapping to get honest uncertainty.
- Measure real reviewer time with a few volunteers instead of counting tiles.

## References

Full details and links are in `research/references.md`.

- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Everingham, M., Van Gool, L., Williams, C. K. I., Winn, J., & Zisserman, A. (2010). The PASCAL Visual Object
  Classes (VOC) Challenge. *International Journal of Computer Vision*, 88(2), 303–338.
- GFDRR, DrivenData & Azavea (2020). *Open Machine Learning Challenge for Urban Resilience: Concluding Report*.
  Global Facility for Disaster Reduction and Recovery.
- Google Research (n.d.). *Open Buildings*. https://sites.research.google/open-buildings/
- Herfort, B., Lautenbach, S., Porto de Albuquerque, J., Anderson, J., & Zipf, A. (2021). The evolution of
  humanitarian mapping within the OpenStreetMap community. *Scientific Reports*, 11, 3037.
- Kendall, A., & Gal, Y. (2017). What uncertainties do we need in Bayesian deep learning for computer vision?
  *Advances in Neural Information Processing Systems 30 (NIPS 2017)*.
- Kohlberger, T., Singh, V., Alvino, C., Bahlmann, C., & Grady, L. (2012). Evaluating segmentation error without
  ground truth. *Medical Image Computing and Computer-Assisted Intervention (MICCAI 2012)*.
- Mnih, V., & Hinton, G. E. (2012). Learning to label aerial images from noisy data. *Proceedings of the 29th
  International Conference on Machine Learning (ICML 2012)*.
- Polsby, D. D., & Popper, R. D. (1991). The third criterion: Compactness as a procedural safeguard against
  partisan gerrymandering. *Yale Law & Policy Review*, 9(2), 301–353.
- Robinson, R., et al. (2018). Real-time prediction of segmentation quality. *Medical Image Computing and
  Computer-Assisted Intervention (MICCAI 2018)*. arXiv:1806.06244.
- Settles, B. (2009). *Active Learning Literature Survey* (Computer Sciences Technical Report 1648). University
  of Wisconsin–Madison.
- Sirko, W., et al. (2021). Continental-scale building detection from high resolution satellite imagery.
  arXiv:2107.12283.
- Van Etten, A., Lindenbaum, D., & Bacastow, T. M. (2018). SpaceNet: A remote sensing dataset and challenge
  series. arXiv:1807.01232.
