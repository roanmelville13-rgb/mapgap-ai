# MapGap AI: Finding the Buildings That AI Misses

> **Student research prototype (IB MYP, 2026).** Fully reproducible, honestly evaluated, and **not**
> production software. The main result is negative: the MapGap score did **not** beat random review
> on held-out areas. That result, and why, is the point of the project.

MapGap AI is a quality-control layer for *existing* AI building-footprint maps. It does not detect
buildings itself. For each 128 m image tile it measures three explainable warning signs in the AI's
predicted footprints and combines them into a 0–100 **review-priority score**. Volunteer mappers could
then check the riskiest tiles first instead of picking tiles at random.

**Research question:** can features computed only from AI building predictions rank tiles so that a
fixed human review budget catches more real mapping error than random review or single-feature baselines?

## Motivation
Humanitarian groups use AI-generated building maps to plan vaccination campaigns, flood response and
aid delivery. In dense informal settlements those maps go wrong in ways that look predictable: touching
roofs merge into one blob, roofs that blend into the ground are missed, and models do worse in places
unlike their training data. Volunteers check AI output by hand, and their time is the bottleneck. If a
simple, explainable score could point them to the worst tiles first, the same hours would fix more of
the map. MapGap tests whether that idea actually works, with a pre-registered experiment on real data.

## How it works
```
 Open Cities drone tile ──┐
                          ├─► Google Open Buildings ─► per-scene  ─► prediction mask
                          │   polygons (the "AI")      shift fix         │
                          │                                              ▼
                          │                         features (predictions only, no labels)
                          │                         • building coverage
                          │                         • connected-region anomaly (merged roofs?)
                          │                         • shape irregularity
                          │                                              │
                          │                     normalise on VALIDATION scenes only
                          │                                              ▼
                          │                 risk score 0–100 = 0.35·coverage + 0.40·region + 0.25·shape
                          │                                              │
                          │                                              ▼
                          │                                   ranked review queue
                          │                                              │
 Open Cities labels ──────┴──────────► evaluation on TEST scenes only ◄──┘
 (ground truth, never used           1 − IoU per tile, Error Capture Rate@k,
  to compute the score)              vs random (1000 seeds), single features, oracle
```
- **Building coverage**: share of the tile predicted as building (coverage, not "density").
- **Connected-region anomaly**: share of predicted area in unusually large connected regions (possible merged roofs).
  A connected region is a "predicted region", not a confirmed building.
- **Shape irregularity**: 1 minus the area-weighted compactness of predicted regions.
- **Geographic split:** whole scenes go to one side. Validation = Accra a42435 + Kampala 4e7c7f;
  test = Accra d41d81 + Dar es Salaam 0a4c40 (an unseen city). The closest cross-split tiles are 3.9 km apart.
- **Pre-registered:** the evaluation design and the fitted variants were committed to git *before* they were run on test.
- **Ties:** tied scores are evaluated as the expected value over a random order of the tied tiles,
  so tie order cannot favour MapGap. The score is a ranking, not a probability of error.

## Data and licences
48 tiles (128 m × 128 m, resampled to 0.25 m/px), 12 random tiles from each of 4 scenes in 3 cities.

| Role | Source | Licence | In this repo? |
|---|---|---|---|
| Drone imagery: Accra a42435, d41d81; Kampala 4e7c7f | Open Cities AI Challenge Tier 1, via the Radiant MLHub S3 mirror | CC BY 4.0 (per-scene STAC item) | Only as figure crops in `results/`, with attribution |
| Drone imagery: Dar es Salaam 0a4c40 | same | ODbL-1.0 (per-scene STAC item) | Only as figure crops in `results/`, with attribution |
| Ground-truth building labels | Open Cities AI Challenge (OpenStreetMap-based) | ODbL-1.0 | No (downloaded by the scripts); drawn in figures |
| AI predictions | Google Open Buildings v3 polygons | CC BY 4.0 or ODbL v1.0, user's choice (used here under CC BY 4.0) | No (downloaded by the scripts); drawn in figures |

Licences were checked on 2026-11-30: Open Cities licences from each scene's own STAC item JSON
(the collection-level licence says "various"), and Google's from the
[Open Buildings FAQ](https://sites.research.google/open-buildings/). All of them allow redistribution
with attribution. Raw imagery, labels and prediction files are still **not** committed (`data/raw/`,
`data/processed/` and `data/predictions/` are gitignored, mainly for size); the scripts download them.
See `DATA_DECISION.md` for formats and the alignment shift.

**Attribution:** imagery and labels from the Open Cities AI Challenge (GFDRR / World Bank, DrivenData, Azavea and
local mapping teams) and © OpenStreetMap contributors, under CC BY 4.0 / ODbL-1.0 as listed above.
Building predictions: Google Open Buildings v3 (Sirko et al., 2021, arXiv:2107.12283), CC BY 4.0.

## Installation
Tested with Python 3.13.18 on Linux. The data step needs internet access (about 3 minutes).
```bash
git clone https://github.com/<your-username>/mapgap-ai.git
cd mapgap-ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Reproduce the whole experiment
Run from the repo root, in this order. Every number in `results/FINDINGS.md` and `research/paper.md`
comes from files these commands write.
```bash
python scripts/prepare_dataset.py        # 48 tiles + ground-truth masks -> data/processed/ (streams remote imagery, ~1 min)
python scripts/prepare_predictions.py    # Google Open Buildings -> prediction masks, per-scene shift (~1.5 min)
python scripts/evaluate_predictions.py   # IoU per tile -> results/metrics/tile_metrics.csv
python scripts/run_analysis.py           # features, split, risk scores -> results/metrics/
python scripts/run_evaluation.py         # pre-registered test-split experiment + figures
python scripts/analyze_results.py        # example tiles + fitted variants (validation only)
```
Seeds are fixed in `config.yaml`. In a fresh-clone test (2026-11-30, new venv) every CSV and JSON in
`results/metrics/` came out byte-for-byte identical to the committed files, and every figure was pixel-identical.

## Run the tests
```bash
pytest          # 122 tests on synthetic masks, about 10 s
```

## Run the demo app
```bash
streamlit run app/main.py
```
Run it from the repo root so the theme in `.streamlit/config.toml` is used. Six pages: Overview,
Map Explorer, Risk Analysis, Review Queue, Evaluation, About the Research. The app only reads saved files
in `results/` plus tile images in `data/processed/` (made by the first two commands above). Anything
missing shows an empty state with the command that creates it. Ground-truth and error views appear only
when **Evaluation mode** is switched on in the sidebar. Screenshots are in `results/screenshots/`.

## Results (verified; test split = 24 tiles, Accra d41d81 + Dar es Salaam)
**How good is the AI?** Pooled IoU over all 48 tiles is **0.642** after the per-scene shift correction
(0.569 without), with tile IoU from 0.20 to 0.79 (`results/metrics/prediction_summary.json`).

**Did MapGap help reviewers? No.** Share of total tile error (1 − IoU) caught by reviewing the top k% of tiles
(`results/metrics/evaluation_results.csv`):

| Strategy | 10% | 20% | 30% | 50% |
|---|---|---|---|---|
| Random (mean of 1000 seeds) | 0.123 | 0.207 | 0.334 | 0.502 |
| Coverage only | 0.115 | 0.200 | 0.303 | 0.469 |
| Connected-region only | 0.148 | 0.231 | 0.341 | 0.481 |
| Shape only | 0.145 | 0.227 | 0.329 | 0.488 |
| **MapGap v1 combined** | **0.140** | **0.219** | **0.317** | **0.488** |
| Oracle (retrospective upper bound) | 0.201 | 0.304 | 0.450 | 0.624 |

- At a 20% budget, MapGap minus random = **+0.012 (95% CI −0.037 to +0.053)**, not distinguishable from zero.
  Spearman ρ between score and error = **−0.07 (CI −0.53 to 0.43)**.
- On missed buildings (false-negative rate) MapGap was **worse** than random (0.173 vs 0.207 at 20%).
- Fitted variants (tuned weights, logistic regression), trained on validation only and tested once, also did not beat random.
- Why: the score mostly tracks density, and density did not track error. The dense Accra test scene had *lower* error than
  sparser Dar es Salaam, and much of the measured "error" turned out to be unlabelled real buildings or leftover misalignment.

Full write-up: `results/FINDINGS.md` (single source of truth) and the report `research/paper.md`.
Figures: `results/figures/` (300 dpi). Example tiles: `results/examples/`.

## Limitations
1. **Small sample:** 24 test tiles from 2 scenes. Bootstrap CIs are tile-level and ignore spatial clustering,
   so the real uncertainty is larger.
2. **Incomplete labels:** whole blocks of visible roofs are missing from the ground truth, so "error" partly measures label gaps.
3. **Registration:** one shift per scene leaves some residual misalignment on some tiles.
4. **Date and resolution gap:** labels are on 2017–2019 drone imagery (3–7 cm); Google v3 predictions come from newer,
   coarser satellite imagery whose capture dates are not published per building.
5. **Ceiling effect:** the test Accra scene is denser than anything in validation, so its scores saturate (3 tiles at 100).
6. **Blind to missed buildings:** the features come only from predictions, so a building the AI missed entirely leaves no signal.
7. **Tiles are not time:** no real reviewer time was measured, so there are no claims about time saved.

MapGap is meant only to *assist* human reviewers. It makes no population, aid-allocation or household-level claims.

## Future work
- Fix the ground truth by hand on a small set of tiles, so "error" measures model mistakes rather than label mistakes.
- Add signals that can hint at missed buildings (image features where nothing was predicted; Google's per-building confidence).
- Test on more scenes and cities, with spatial block bootstrapping.
- Optional post hoc check (1st–99th percentile normalisation), clearly labelled as not the primary result.
- Measure real reviewer time with a few volunteer mappers.

## Repository layout
```
app/main.py            Streamlit app (UI only; reads saved results)
src/mapgap/            config, data_loader, features, risk_scoring, evaluation, prioritization, app_data
scripts/               the six pipeline steps above; scripts/data_probe/ = one-off data-access checks
tests/                 pytest unit tests (synthetic masks, for testing code only)
config.yaml            all paths, weights, seeds, budgets and the pre-registered evaluation design
results/               FINDINGS.md, metrics/ (CSV/JSON), figures/, examples/, screenshots/
research/              paper.md (report) and references.md (verified sources)
docs/                  demo script and project pitch
data/                  raw/, processed/, predictions/ (gitignored; created by the scripts)
```
Project notes: `SPEC.md` (original spec), `FEASIBILITY.md`, `DATA_DECISION.md`, `PROGRESS.md`, and `CLAUDE.md`
(the rules followed while building with an AI coding assistant).

## Credits
- Data: Open Cities AI Challenge (GFDRR / World Bank, DrivenData, Azavea, and the local mapping communities in Accra,
  Kampala and Dar es Salaam), OpenStreetMap contributors, Google Research Open Buildings.
- Libraries: NumPy, SciPy, scikit-image, scikit-learn, pandas, rasterio/GDAL, GeoPandas, Shapely, pyproj, s2sphere,
  Matplotlib, Streamlit, pytest.
- Built by Lucas as an IB MYP project, with Claude (Anthropic) as a coding assistant. All results come from the code in
  this repo; sources are listed in `research/references.md`.

## Licence
Code: MIT (see `LICENSE`). Data, and figures made from the data, keep their own licences (see the table above).
