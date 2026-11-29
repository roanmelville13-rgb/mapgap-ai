# CLAUDE.md: MapGap AI

Read this first every session. Full spec: `SPEC.md`. Status: `PROGRESS.md`. Scope and risks: `FEASIBILITY.md`.

## Goal
MapGap AI ("Finding the buildings that AI misses") is an explainable quality-control tool for
existing AI building-footprint predictions. It gives each image tile a 0–100 **review-priority
score** and ranks tiles so human reviewers check the riskiest first. We do NOT build or train a
building detector. The research question: does ranking by prediction-derived features capture
more real segmentation error within a fixed review budget than random review and single-feature
baselines? A negative or mixed answer is a valid result and must be reported as such.

Owner: Lucas, IB MYP 10 student, ~10–15 h/week for 3 weeks (30–45 h total). Explain concepts
clearly; keep the system simple enough for Lucas to defend in an interview.

## Data-integrity rules (non-negotiable)
1. **Ground truth never feeds the risk score.** Features and scores use predictions (and imagery)
   only. Ground truth is for evaluation, plus any explicitly separated calibration/validation set.
2. **Geographic train/test split.** Split by area/scene, never by random tile. Neighbouring or
   overlapping crops never sit on both sides. Never tune weights or thresholds on the test set.
3. **No fake data or stats.** Never invent numbers, results, citations or probability values.
   No hardcoded metrics in the app; show an empty state if evaluation hasn't run. Synthetic masks
   are for unit tests and UI dev only, never evidence. Say plainly what was and wasn't run.
4. **Coverage ≠ density.** `building coverage = predicted building pixels / valid pixels`.
   Never call it "density". Component count per area is a labelled *proxy*.
5. **Connected components ≠ buildings.** A component in a semantic mask is a "predicted region",
   never a confirmed building. No instance-level claims unless we truly have instance data.
6. Risk score is a ranking, not a probability of error ("80" ≠ 80% chance).
   Tied scores: evaluation uses the expected value over random tie order (`selection_weights`);
   tile-ID order is for display only. Never change scoring after seeing test results; post-hoc
   variants are labelled "post hoc, not the primary result" and never replace the main results.
7. If probability maps don't exist, omit uncertainty features. Never derive them from binary masks.
8. Missing building in labels ≠ no building in reality. Document label dates and quality.
9. Respect licences: don't commit or redistribute imagery whose licence forbids it.
10. Ethics: assist human review only. No population/aid claims, no household-level detail.

## Code-quality rules
- Descriptive names, type hints, docstrings. Business logic in `src/mapgap/`, UI in `app/` only.
- Handle empty masks, full masks, zero denominators, mismatched dimensions, missing files,
  with clear error messages.
- One central config (`config.yaml`): paths, weights, seeds, tile size. No hardcoded local paths.
- Fixed random seeds. Every result reproducible from a documented command.
- pytest for core maths: empty/full mask, single/separate/touching regions, mismatched shapes,
  missing probability map, perfect vs fully wrong prediction, score range 0–100, ranking ties.
- Build in small working milestones; never dump large untested code. After each stage, report:
  what was built, files changed, what was actually tested, what's left, next step.
- Large data, imagery and secrets stay out of git (`data/raw`, `data/processed` gitignored).

## Repo structure (repo root: `/mnt/project-files/mapgap-ai`, local git, no GitHub remote yet)
```
mapgap-ai/
├── app/main.py            # Streamlit UI: 6 pages, empty states, reads results/ only (theme: .streamlit/config.toml)
├── src/mapgap/
│   ├── config.py          # loads config.yaml (paths, weights, seeds, budgets)
│   ├── data_loader.py     # tiles, masks, polygon→mask, shape checks, per-scene shift
│   ├── features.py        # coverage, connected-region anomaly, shape irregularity, confidence
│   ├── risk_scoring.py    # percentile normalisation + weighted 0–100 score + explanation
│   ├── evaluation.py      # IoU, 1−IoU, FN rate, FP share, error overlay
│   └── prioritization.py  # ranking (ties by tile ID), Error Capture Rate@k, random, oracle
│   └── app_data.py        # app helpers: load saved results, explanations, overlays (no Streamlit code)
├── scripts/data_probe/    # one-off data-access checks (DATA_DECISION.md)
├── tests/                 # pytest, synthetic masks only
├── data/{raw,processed,predictions,sample}/   # raw + processed gitignored
├── results/{figures,metrics,examples,probe}/  # app reads results/metrics/evaluation_summary.json
├── research/              # paper.md, references.md (later)
├── config.yaml, requirements.txt, pyproject.toml, README.md, LICENSE, .gitignore
└── CLAUDE.md, PROGRESS.md, FEASIBILITY.md, DATA_DECISION.md, SPEC.md
```
Pipeline: tiles + predictions → features table (CSV) → risk scores (CSV) → ranking →
evaluation vs ground truth (CSV/JSON + figures) → Streamlit reads saved results on CPU.
Dev setup: `pip install -r requirements.txt && pip install -e .` (Python 3.13.18). On the shared mount,
git needs `safe.directory` (e.g. `GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'`).
