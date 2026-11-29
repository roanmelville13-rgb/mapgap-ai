# PROGRESS.md: MapGap AI

Last updated: 2026-11-29. Plan follows SPEC.md §15 (3 weeks, ~10–15 h/week).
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

## Current
- [ ] Week 1, Days 3–4: add Google Open Buildings predictions to the same tiles (with per-scene shift), compute IoU; decide primary metric

## Next
### Week 1: Data and foundation
**Days 1–2: Architecture and dataset**
- [x] Verify Open Cities access, format, licence and resolution (via Radiant MLHub S3 mirror; source.coop blocked here)
- [x] Verify a prediction source covering the same area (Google Open Buildings; per-building image date still unverified)
- [ ] Decide primary error metric and write it down *before* any experiment
- [x] Local repo, venv, `requirements.txt`, `config.yaml`, `.gitignore` (GitHub remote still to create)
- [x] Load and display one real aerial tile with its ground-truth footprints
- Milestone: a genuine image + annotations load and line up ✅ (2026-11-29)

**Days 3–4: Predictions and evaluation**
- [ ] Get real predictions for the same tiles; convert to one mask format
- [ ] Verify spatial alignment: estimate + apply one shift per scene (6-tile check done for a42435)
- [x] Implement tile IoU, FP/FN pixels, with explicit empty-mask handling (unit-tested; not yet run on real tiles)
- [x] Error overlay function (TP green / FP orange / FN red); not yet shown in the app
- Milestone: real predictions compared against real ground truth

**Days 5–7: Feature extraction**
- [x] Building coverage (code + tests)
- [x] Connected-region anomaly (largest, median, largest/median ratio, share in large regions) (code + tests)
- [x] Shape irregularity (compactness, solidity) (code + tests)
- [x] Unit tests for the edge cases listed in CLAUDE.md
- [ ] Feature table for all tiles (no ground truth used)
- Milestone: per-tile feature CSV built from predictions only

### Week 2: Algorithm and experiments
**Days 8–10: Risk scoring**
- [ ] Percentile/robust normalisation, fitted on dev areas only
- [ ] Weighted v1 score (0.35 / 0.40 / 0.25), saved in config
- [ ] Rank tiles; inspect top and bottom examples; edge-case tests
- Milestone: reproducible risk-ranked tile list

**Days 11–12: Evaluation experiment**
- [ ] Random baseline (≥1,000 seeds, mean ± spread)
- [ ] Single-feature baselines (coverage, connected-region, shape) + oracle upper bound
- [ ] Error Capture Rate@10/20/30/50%, Spearman, Precision@k
- [ ] Plots: capture curve, 20% bar chart, risk-vs-error scatter
- Milestone: we know whether MapGap beats baselines on held-out areas

**Days 13–14: Analyse results**
- [ ] Study successes *and* failures
- [ ] Optional weight check on dev/validation areas only
- [ ] Publication-quality figures; write preliminary conclusions
- Milestone: credible findings with known limitations

### Week 3: Application and publication
**Days 15–17: Streamlit app**
- [ ] Map explorer with overlays + risk breakdown
- [ ] Review queue table
- [ ] Evaluation dashboard reading saved results; About page
- Milestone: working interface on real saved results

**Days 18–19: Research report**
- [ ] Methods, dataset, scoring, results, figures, limitations, references (3–5 pages)
- Milestone: complete draft report

**Days 20–21: Finalisation**
- [ ] End-to-end test, bug fixes, reproducibility check from a clean clone
- [ ] README with exact commands; licence; screenshots
- [ ] Optional: deploy demo, record video, write pitch
- Milestone: documented, evaluated research prototype

## Blockers
- No GitHub remote yet: repo is local only (needs Lucas to create/connect a GitHub repo)
- Google polygons are shifted ~3–4.5 m from the drone labels; needs per-scene correction before IoU means anything
- Date gap: labels 2018–19 vs Google v3 (2023 release); exact Google image dates unverified
- Ground-truth labels miss some visible buildings, so some "false positives" will be real buildings (document; CLAUDE.md rule 8)
- source.coop and Hugging Face are blocked from the cloud environment (Radiant MLHub S3 mirror works)

## Deliverables
- [ ] A. Python analysis system (tiles + predictions → 0–100 review-priority score)
- [ ] B. Streamlit app "MapGap AI" (explorer, queue, evaluation, about)
- [ ] C. Reproducible experiment vs random + single-feature baselines
- [ ] D. Research report (3–5 pages)
- [ ] E. Public GitHub repo (code, tests, README, licence, instructions, results)
- [ ] F. Portfolio materials (screenshots / demo video / pitch), optional if time is short

## Still stubs / not done
- `data_loader.estimate_scene_shift` raises NotImplementedError (logic is in `scripts/data_probe/offset.py`)
- No `scripts/prepare_data.py`, `run_analysis.py`, `run_evaluation.py` yet
- App pages other than Overview/About are placeholders
- Only 1 scene so far: all 10 tiles are dense (GT coverage 0.33–0.50); need more scenes for low-density tiles
- Visible unlabelled roofs in several tiles (e.g. r002_c009, r003_c011, r004_c006): labels are incomplete
