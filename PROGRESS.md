# PROGRESS.md: MapGap AI

**Status: FINAL (2026-11-30).** All deliverables done except the GitHub push (see Blockers).
Last updated: 2026-11-30. Plan follows SPEC.md §15 (3 weeks, ~10–15 h/week).
Update this file at the end of every session. Tick only what was actually run and checked.

## Completed
- [x] Read full spec; saved text copy as `SPEC.md`
- [x] Wrote `CLAUDE.md` (project memory), `PROGRESS.md`, `FEASIBILITY.md`
- [x] Dataset + prediction source chosen: Open Cities labels + Google Open Buildings v3 (see `DATA_DECISION.md`)
- [x] Downloaded 1 real tile (Accra a42435, 256 m, 0.25 m/px) + 492 labels + Google polygons into `data/raw/`
- [x] Probe overlay of Google vs labels on that tile (`results/probe/`); found a consistent ~3–4.5 m shift
- [x] Repo set up at `/mnt/project-files/mapgap-ai` (local git): pinned deps (Python 3.13.18), config.yaml, MIT licence, README
- [x] `src/mapgap/` modules; core maths implemented (coverage, regions, shape, scoring, IoU, ranking, ECR@k, random/oracle)
- [x] 49 pytest tests pass (synthetic masks only); Streamlit shell starts and renders empty state (checked in headless browser)
- [x] Real data loading in `data_loader.py`: remote COG window reads, label loading/repair, CRS + overlap checks, rasterising
- [x] `scripts/prepare_dataset.py`: 10 random 128 m tiles (512 px, 0.25 m/px) from Accra a42435 → `data/processed/` + `tiles.csv`
- [x] `results/examples/first_tile.png` + `tiles_overview.png`: GT lines up with roofs (checked by eye); 58 tests pass
- [x] Scaled to 48 tiles from 4 scenes (2× Accra, Kampala, Dar es Salaam), label coverage 0–61%
- [x] `scripts/prepare_predictions.py`: Google Open Buildings → prediction masks + polygons, per-scene shift from non-tile cells
- [x] `scripts/evaluate_predictions.py`: real IoU per tile → `results/metrics/`; overlays + alignment check in `results/examples/`
- [x] Real result: pooled IoU 0.642 shift-corrected (0.569 uncorrected), tile IoU 0.20–0.79; 63 tests pass
- [x] `features.py` finished (m² units, solidity, uncertainty only from real probability maps, ground-truth column guard)
- [x] `scripts/run_analysis.py` → `results/metrics/features.csv` (48 tiles) + `feature_correlations.csv` + `results/examples/feature_extremes.png`; 72 tests pass
- [x] Polygon-level features from Google's own outlines (+ `polygon_feature_extremes.png`); 78 tests pass
- [x] Scene-level split (`data/processed/split.csv`): validation = Accra a42435 + Kampala; test = Accra d41d81 + Dar es Salaam; closest cross-split tiles 3,976 m apart
- [x] Risk score v1 (0.35/0.40/0.25), 5–95th percentile bounds fitted on validation only → `results/metrics/risk_scoring_config.json`
- [x] `results/metrics/risk_scores.csv`: score, per-feature points, explanation, overall + within-split ranks for 48 tiles; 89 tests pass
- [x] Tie rule fixed: evaluation uses expected value over random tie order (`selection_weights`), tile-ID order is display only; 95 tests pass
- [x] Ceiling effect written up as a limitation in `results/FINDINGS.md` and `research/paper.md` (method kept as fitted)
- [x] Evaluation design pre-registered and committed before running (`config.yaml`, results/FINDINGS.md §0)
- [x] `scripts/run_evaluation.py` run on 24 test tiles → `results/metrics/evaluation_results.csv`, `random_baseline.csv`, `spearman.csv`, `evaluation_summary.json`; 4 figures at 300 dpi in `results/figures/`
- [x] Main result: MapGap v1 ≈ random (ECR@20% 0.219 vs 0.207, diff CI −0.037 to +0.053; ρ = −0.07). Worse than random on FN rate. Written up in results/FINDINGS.md §5
- [x] Step 8 analysis: 4 example figures in `results/examples/` (highest risk, lowest risk, wrong high-risk/low-error, wrong low-risk/high-error)
- [x] Fitted variants pre-registered (commit 0e73aba), fitted on validation only, evaluated once on test (`scripts/analyze_results.py` → `fitted_evaluation_results.csv`, `fitted_spearman.csv`, `fitted_models.json`). None beat random or v1; reported separately from the heuristic
- [x] FINDINGS moved to `results/FINDINGS.md` (single source of truth): what worked, what didn't, examples, fitted variants, limitations
- [x] Streamlit app: 6 pages (Overview, Map Explorer, Risk Analysis, Review Queue, Evaluation, About), all stats read from `results/`, empty states when files are missing; logic in `src/mapgap/app_data.py`, UI in `app/main.py`, theme in `.streamlit/config.toml`
- [x] Clicked through every page in a headless browser (no exceptions or console errors); 8 screenshots in `results/screenshots/`; 122 tests pass (27 new app tests, incl. empty-state and real-results smoke tests)
- [x] Research report `research/paper.md` (~3,700 words incl. tables and references, 2 tables, 3 figures): all 100 numbers checked by script against `results/metrics/`; 13 sources verified by search and listed with links in `research/references.md` (2 small details flagged "not checked")

- [x] Fresh-clone reproducibility test (2026-11-30): `git clone` → new venv → `pip install -r requirements.txt && pip install -e .` → all six README pipeline commands → `pytest` (122 passed) → `streamlit run app/main.py` (all 6 pages clicked in a headless browser, no exceptions or console errors). Every CSV/JSON in `results/metrics/` byte-identical to the committed files; every figure pixel-identical (only PNG metadata differs). Nothing broke; data step took ~2 min
- [x] Licence audit (2026-11-30): per-scene STAC items checked (a42435, d41d81, 4e7c7f imagery CC BY 4.0; 0a4c40 imagery ODbL-1.0; labels ODbL-1.0); Google Open Buildings verified as CC BY 4.0 or ODbL v1.0 (user's choice) on its FAQ page. All allow redistribution with attribution. Only figure crops are committed; raw imagery/labels/predictions stay gitignored. Attribution added to README
- [x] `scripts/data_probe/*.py`: absolute `/mnt/project-files` paths replaced with repo-relative paths
- [x] README rewritten: description, motivation, pipeline diagram, data + licence table, install/reproduce/test/app commands, verified results, limitations, future work, credits
- [x] `docs/demo_script.md` (2-minute demo, timed, with app actions) and `docs/pitch.md` (3-sentence pitch)

## Current
- [ ] Push to GitHub (waiting on Lucas: repo name, visibility, and a working GitHub login). Then set `app.github_url` in `config.yaml` and the clone URL in README
- Optional, not run: post hoc 1–99 percentile run, labelled "post hoc, not the primary result"

## Next
### Week 1: Data and foundation
**Days 1–2: Architecture and dataset**
- [x] Verify Open Cities access, format, licence and resolution (via Radiant MLHub S3 mirror; source.coop blocked here)
- [x] Verify a prediction source covering the same area (Google Open Buildings; per-building image date still unverified)
- [x] Decide primary error metric and write it down *before* any experiment (1 − IoU, pre-registered in config.yaml)
- [x] Local repo, venv, `requirements.txt`, `config.yaml`, `.gitignore` (GitHub remote still to create)
- [x] Load and display one real aerial tile with its ground-truth footprints
- Milestone: a genuine image + annotations load and line up ✅ (2026-11-29)

**Days 3–4: Predictions and evaluation**
- [x] Get real predictions for the same tiles; convert to one mask format
- [x] Verify spatial alignment: one shift per scene, estimated on non-tile cells; checked by eye on 4 tiles
- [x] Implement tile IoU, FP/FN pixels and rates, with explicit empty-mask rules (run on 48 real tiles)
- [x] Error overlay (TP green / FP orange / FN red), saved for 8 random tiles; not yet in the app
- Milestone: real predictions compared against real ground truth ✅ (2026-11-29)

**Days 5–7: Feature extraction**
- [x] Building coverage (code + tests)
- [x] Connected-region anomaly (largest, median, largest/median ratio, share in large regions) (code + tests)
- [x] Shape irregularity (compactness, solidity) (code + tests)
- [x] Unit tests for the edge cases listed in CLAUDE.md
- [x] Feature table for all tiles (no ground truth used); 3 most extreme tiles per feature inspected
- Milestone: per-tile feature CSV built from predictions only ✅ (2026-11-29)

### Week 2: Algorithm and experiments
**Days 8–10: Risk scoring**
- [x] Percentile/robust normalisation, fitted on validation scenes only
- [x] Weighted v1 score (0.35 / 0.40 / 0.25), saved in config + JSON
- [x] Rank tiles (ties by tile ID); edge-case tests. Top/bottom inspected in `results/examples/` (Step 8)
- Milestone: reproducible risk-ranked tile list ✅ (2026-11-29)

**Days 11–12: Evaluation experiment**
- [x] Random baseline (1,000 seeds, mean ± spread)
- [x] Single-feature baselines (coverage, connected-region, shape) + oracle upper bound
- [x] Error Capture Rate@10/20/30/50%, Spearman, Precision@k, bootstrap CIs
- [x] Plots: capture curve, 20% bar chart, risk-vs-error scatter, error by coverage
- Milestone: we know whether MapGap beats baselines on held-out areas ✅ (2026-11-29: it does not)

**Days 13–14: Analyse results**
- [x] Study successes *and* failures (`results/examples/`, results/FINDINGS.md §6)
- [x] Weight tuning + logistic regression on validation only, one test evaluation (results/FINDINGS.md §7)
- [x] Figures at 300 dpi; preliminary conclusions in results/FINDINGS.md
- Milestone: credible findings with known limitations ✅ (2026-11-29)

### Week 3: Application and publication
**Days 15–17: Streamlit app**
- [x] Map explorer with overlays (image / prediction / GT / error, opacity slider, legend) + risk breakdown
- [x] Review queue table (sort, filter, inspection budget, open tile)
- [x] Evaluation dashboard reading saved results; About page
- Milestone: working interface on real saved results ✅ (2026-11-29)

**Days 18–19: Research report**
- [x] Methods, dataset, scoring, results, figures, limitations, references (3–5 pages)
- Milestone: complete draft report ✅ (2026-11-30)

**Days 20–21: Finalisation**
- [x] End-to-end test, bug fixes, reproducibility check from a clean clone (2026-11-30, no breakages)
- [x] README with exact commands; licence; screenshots
- [x] Demo script + pitch written (`docs/`). Not done: deployed demo, recorded video
- Milestone: documented, evaluated research prototype ✅ (2026-11-30)

## Blockers
- No GitHub remote yet: repo is local only. The cloud session's GitHub token is invalid, so Lucas creates the repo and pushes (or reconnects GitHub)
- Shift correction done, but it is one translation per scene; small leftover misalignment remains on some tiles
- Date gap: labels 2018–19 vs Google v3 (2023 release); exact Google image dates unverified
- Ground-truth labels miss some visible buildings (whole blocks in acc_d41d81_r010_c009), so some "false positives" will be real buildings (document; CLAUDE.md rule 8)
- source.coop and Hugging Face are blocked from the cloud environment (Radiant MLHub S3 mirror works)

## Findings to carry forward
- Features overlap strongly (Spearman 0.59–0.89 with each other; `results/metrics/feature_correlations.csv`).
  In dense tiles, touching predicted footprints merge into block-sized regions, so connected-region and shape
  features mostly track coverage. The "combined vs coverage alone" comparison is therefore critical.
- Almost all extreme tiles come from one scene (Accra d41d81, median coverage 0.58), so scene effects may dominate.
- Polygon-level features added (Google's own outlines, centroid inside tile): `poly_largest_m2`, `poly_large_share`,
  `poly_largest_to_median`, `poly_compactness`, `poly_solidity`, `poly_touching_share`, `poly_count_per_ha`.
  They are nearly independent of coverage (Spearman −0.05 to 0.17; solidity −0.41), while `poly_touching_share`
  tracks coverage (0.75): the mask-region features mostly measured buildings that touch.
  Visual check (`results/examples/polygon_feature_extremes.png`): the most extreme tiles are mostly Dar es Salaam
  tiles with genuinely large formal buildings (not merges), plus some multi-roof outlines in dense Accra
  (`acc_d41d81_r010_c009`). Tiles with only 1–2 outlines give noisy shape values.
  Whether any of this predicts error is untested (deliberately not checked against ground truth before the dev/test split).
- Uncertainty features skipped: no per-pixel probability maps. Per-building confidence is in `confidence_*` columns, not in the v1 score.

- Score saturation on the test split (out-of-distribution Accra d41d81): method KEPT as fitted (Lucas, 2026-11-29);
  documented in results/FINDINGS.md + paper Limitations.
- Queued, only AFTER main results are locked: 1st–99th percentile sensitivity run, labelled "post hoc, not the primary result".

## Deliverables
- [x] A. Python analysis system (tiles + predictions → 0–100 review-priority score)
- [x] B. Streamlit app "MapGap AI" (explorer, queue, evaluation, about)
- [x] C. Reproducible experiment vs random + single-feature baselines (verified from a fresh clone)
- [x] D. Research report (`research/paper.md`)
- [ ] E. GitHub repo: everything is committed and ready; push still to do
- [x] F. Portfolio materials: 8 screenshots, demo script, pitch (no video recorded)

## Still stubs / not done
- Visible unlabelled roofs in several tiles (e.g. r002_c009, r003_c011, r004_c006): labels are incomplete
