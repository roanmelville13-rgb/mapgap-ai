# MapGap AI: Finding the Buildings That AI Misses

> **Status: early research prototype (Week 1 of 3).** The project is set up, but the
> experiment has not been run, so there are **no results yet**. Nothing here is production software.

MapGap AI is a quality-control layer for *existing* AI building-footprint maps. It does not
detect buildings itself. It looks at the predicted footprints for each image tile, measures a few
explainable warning signs, and gives the tile a 0–100 **review-priority score**. Volunteers can then
check the riskiest tiles first instead of choosing at random.

**Research question:** can features of AI building predictions rank tiles so that a limited
human review budget catches more real mapping error than random review or single-feature baselines?

## Motivation
In dense informal settlements, building detectors merge touching roofs, miss roofs that blend into
the ground, and do worse in places unlike their training data. Humanitarian mappers check AI output
by hand, and their time is limited. See `SPEC.md` for the full background.

## How it works
```
aerial tile ──► AI building predictions ──► features ──► risk score (0–100) ──► ranked review queue
                (Google Open Buildings)     coverage                                │
                                            connected-region anomaly                ▼
                                            shape irregularity          evaluation vs ground truth
                                                                        (Open Cities labels, eval only)
```
- **Building coverage**: share of the tile predicted as building (coverage, not density).
- **Connected-region anomaly**: share of predicted area sitting in unusually large blobs (possible merged roofs).
- **Shape irregularity**: 1 minus the area-weighted compactness of predicted regions.
- Ground truth is used **only** for evaluation, never to compute the score.
- **Split:** whole scenes are either validation (Accra a42435, Kampala) or test (Accra d41d81, Dar es Salaam).
  Score normalisation is fitted on validation only and frozen in `results/metrics/risk_scoring_config.json`.
- **Ties:** when tiles share a score, evaluation reports the expected result over a random order of the tied
  tiles, so tie order cannot favour MapGap. The review queue lists ties by tile ID for display only.

## Data
| Role | Source | Licence |
|---|---|---|
| Imagery + ground-truth labels | Open Cities AI Challenge (Tier 1), via the Radiant MLHub S3 mirror | Imagery CC BY 4.0, labels ODbL-1.0 (check each scene) |
| AI predictions | Google Open Buildings v3 | CC BY 4.0 / ODbL (to confirm) |

See `DATA_DECISION.md` for formats, the ~3–4 m alignment shift we found, and download commands.
Raw imagery and labels are **not** committed (`data/raw/` is gitignored).

## Installation
Tested with Python 3.13.18 on Linux.
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Run the tests
```bash
pytest
```

## Run the demo app
Run from the repo root, so the theme in `.streamlit/config.toml` is used:
```bash
streamlit run app/main.py
```
Six pages: Overview, Map Explorer, Risk Analysis, Review Queue, Evaluation, About the Research.
The app only reads saved files in `results/` (and tile images in `data/`, which are gitignored).
Any missing file shows an empty state with the command that creates it. Ground-truth views and
verified-error columns appear only when **Evaluation mode** is switched on in the sidebar.
Screenshots: `results/screenshots/`.

## Reproducing the experiment
```bash
python scripts/prepare_dataset.py        # tiles + ground-truth masks -> data/processed/
python scripts/prepare_predictions.py    # Google Open Buildings -> prediction masks (per-scene shift)
python scripts/evaluate_predictions.py   # IoU per tile -> results/metrics/tile_metrics.csv
python scripts/run_analysis.py           # features, split, risk scores
python scripts/run_evaluation.py         # pre-registered test-split experiment + figures
python scripts/analyze_results.py        # examples + fitted variants (validation only)
```
Results are written up in `results/FINDINGS.md`.

## Repository layout
```
app/main.py            Streamlit app (reads saved results only)
src/mapgap/            config, data_loader, features, risk_scoring, evaluation, prioritization, app_data
tests/                 pytest unit tests (synthetic masks, for testing code only)
scripts/data_probe/    one-off scripts used to check data access (see DATA_DECISION.md)
config.yaml            all paths, weights, seeds and budgets
data/  results/  research/
```
Project notes: `CLAUDE.md` (rules), `PROGRESS.md` (checklist), `FEASIBILITY.md`, `DATA_DECISION.md`, `SPEC.md`.

## Limitations (so far)
Pilot study on a small number of scenes; predictions and labels come from different years and
different imagery; pixel IoU is not the same as humanitarian impact. Fuller list to come.

## Credits
Open Cities AI Challenge (GFDRR / World Bank, DrivenData, Azavea, local mapping communities),
OpenStreetMap contributors, Google Open Buildings. Libraries: NumPy, SciPy, scikit-image, pandas,
rasterio, GeoPandas, Shapely, Streamlit.

## Licence
Code: MIT (see `LICENSE`). Data keeps its own licences.
