# MapGap AI: Prioritising Human Review of AI Building Maps (draft)

_Draft outline. Sections are filled in as results become available. All numbers must come from
`results/` and match results/FINDINGS.md._

## Abstract
_To write after the experiment._

## 1. Introduction
## 2. Related work
## 3. Research question
## 4. Data
## 5. Method
### 5.1 Features
### 5.2 MapGap Risk Score v1
### 5.3 Evaluation design (split, error metric, baselines, tie rule)
Tied scores are evaluated with the expected value over a uniformly random order of the tied tiles,
so tie order cannot favour any method.

## 6. Results
_Not run yet._

## 7. Discussion

## 8. Limitations
- **Ceiling effect / out-of-distribution test scene.** Normalisation bounds were fitted on the validation
  scenes (Accra a42435, Kampala). The test scene Accra d41d81 is denser than any validation tile: 8 of its
  12 tiles exceed the validation 95th percentile for coverage and 8 for shape irregularity. Clipped values
  make the score saturate (median 96.4 in d41d81; 3 test tiles score exactly 100), which limits how well
  the score can separate tiles in that scene. We did not change the method after seeing the test data.
  A 1st–99th percentile version is reported separately as a post hoc sensitivity analysis.
- Incomplete ground-truth labels: some measured "false positives" are real, unlabelled buildings.
- Predictions (Google Open Buildings v3) come from newer imagery than the 2017–2019 drone labels, and a
  per-scene registration shift had to be estimated.
- Pilot scale: 48 tiles from 4 scenes in 3 cities; results may not generalise.

## 9. Future work
## References
