"""Analyse the prioritisation results and try FITTED variants (validation only, test once).

Part A: examples (test tiles, v1 heuristic). Pre-specified selection:
  - highest risk: top 3 test tiles by risk score
  - lowest risk: bottom 3 test tiles by risk score
  - false alarms (high risk, low error): among the top third by risk, the 3 with the lowest 1 - IoU
  - misses (low risk, high error): among the bottom third by risk, the 3 with the highest 1 - IoU
  -> results/examples/{highest_risk,lowest_risk,wrong_high_risk_low_error,wrong_low_risk_high_error}.png

Part B: fitted variants (config.yaml -> fitted_models, pre-registered). Trained on VALIDATION tiles only:
  - tuned_weights: grid search of the 3 weights maximising mean validation ECR over budgets
  - logreg_main: logistic regression on the 3 normalised components, target = high error
  - logreg_exploratory: same plus 3 polygon features (exploratory)
  Then each is evaluated ONCE on the test tiles with the same metrics/tie rule/bootstrap as
  run_evaluation.py. The v1 heuristic is re-evaluated alongside as a consistency check.
  -> results/metrics/fitted_models.json, fitted_evaluation_results.csv, fitted_spearman.csv

Usage: python scripts/analyze_results.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_evaluation import random_metrics, selection_metrics  # noqa: E402  same metric code as the main experiment

from mapgap.config import load_config  # noqa: E402
from mapgap.evaluation import error_overlay  # noqa: E402
from mapgap.prioritization import budget_to_k  # noqa: E402

COMPONENTS = ["coverage_norm", "connected_region_norm", "shape_irregularity_norm"]


def load_table(cfg) -> pd.DataFrame:
    m = cfg.metrics_dir
    split = pd.read_csv(cfg.processed_dir / "split.csv")
    scores = pd.read_csv(m / "risk_scores.csv").drop(columns=["scene_id", "split"])
    feats = pd.read_csv(m / "features.csv")[["tile_id", "poly_largest_m2", "poly_large_share", "poly_solidity"]]
    errs = pd.read_csv(m / "tile_metrics.csv")[["tile_id", "iou", "error_severity", "fn_rate"]]
    df = split.merge(scores, on="tile_id").merge(feats, on="tile_id").merge(errs, on="tile_id")
    df["poly_largest_m2_log"] = np.log1p(df["poly_largest_m2"])
    return df


# ---------------------------------------------------------------- Part A: examples
def save_examples(test: pd.DataFrame, cfg) -> dict[str, list[str]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    t = test.sort_values(["risk_score", "tile_id"], ascending=[False, True]).reset_index(drop=True)
    third = len(t) // 3
    groups = {
        "highest_risk": ("Highest risk (top 3 by MapGap score)", t.head(3)),
        "lowest_risk": ("Lowest risk (bottom 3 by MapGap score)", t.tail(3)),
        "wrong_high_risk_low_error": ("MapGap wrong: high risk but low error (top third by risk, lowest 1 − IoU)",
                                      t.head(third).nsmallest(3, "error_severity")),
        "wrong_low_risk_high_error": ("MapGap wrong: low risk but high error (bottom third by risk, highest 1 − IoU)",
                                      t.tail(third).nlargest(3, "error_severity")),
    }
    proc, preds = cfg.processed_dir, cfg.data_dir / "predictions"
    tiles = pd.read_csv(proc / "tiles.csv").set_index("tile_id")
    out = cfg.results_dir / "examples"
    chosen = {}
    for name, (title, rows) in groups.items():
        fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
        for ax, r in zip(axes, rows.itertuples(index=False)):
            rgb = np.asarray(Image.open(proc / tiles.loc[r.tile_id, "image_path"]).convert("RGB"))
            gt = np.asarray(Image.open(proc / tiles.loc[r.tile_id, "gt_mask_path"])) > 0
            pred = np.asarray(Image.open(preds / "masks" / f"{r.tile_id}.png")) > 0
            ax.imshow(rgb); ax.imshow(error_overlay(pred, gt)); ax.axis("off")
            ax.set_title(f"{r.tile_id}\nrisk {r.risk_score:.0f}/100 | 1 − IoU {r.error_severity:.2f} | FN rate {r.fn_rate:.2f}", fontsize=9)
        fig.legend(handles=[Patch(color=(40/255, 167/255, 69/255), label="TP"), Patch(color=(1, 140/255, 0), label="FP (not in labels)"),
                            Patch(color=(220/255, 20/255, 60/255), label="FN (labelled, not predicted)")], loc="lower center", ncol=3, fontsize=9)
        fig.suptitle(title + ". Test split, real data.", fontsize=11)
        fig.tight_layout(rect=(0, 0.06, 1, 0.94)); fig.savefig(out / f"{name}.png", dpi=150); plt.close(fig)
        chosen[name] = rows["tile_id"].tolist()
        print(f"{name}: " + ", ".join(f"{r.tile_id} (risk {r.risk_score:.0f}, err {r.error_severity:.2f})" for r in rows.itertuples()))
    return chosen


# ---------------------------------------------------------------- Part B: fitted variants
def tune_weights(val: pd.DataFrame, budgets, step: float, v1: dict) -> tuple[dict, float]:
    e = val["error_severity"].to_numpy(float); n = len(val)
    X = val[COMPONENTS].to_numpy(float)
    grid = np.round(np.arange(0, 1 + 1e-9, step), 10)
    v1_vec = np.array([v1["coverage"], v1["connected_region"], v1["shape_irregularity"]])
    best = None
    for a, b in itertools.product(grid, grid):
        c = round(1 - a - b, 10)
        if c < -1e-9:
            continue
        w = np.array([a, b, max(c, 0.0)])
        s = X @ w
        obj = np.mean([selection_metrics(s, e, budget_to_k(n, bud), np.inf)[0] for bud in budgets])
        key = (round(obj, 10), -np.abs(w - v1_vec).sum())
        if best is None or key > best[0]:
            best = (key, w, obj)
    w = best[1]
    return dict(coverage=float(w[0]), connected_region=float(w[1]), shape_irregularity=float(w[2])), float(best[2])


def fit_logreg(val: pd.DataFrame, features: list[str], threshold: float, C: float, class_weight: str):
    X = val[features].copy()
    medians = X.median()
    X = X.fillna(medians)
    scaler = StandardScaler().fit(X)
    y = (val["error_severity"] >= threshold).astype(int)
    model = LogisticRegression(C=C, class_weight=class_weight, max_iter=1000).fit(scaler.transform(X), y)
    return model, scaler, medians, int(y.sum())


def predict_logreg(df, features, model, scaler, medians) -> np.ndarray:
    return model.predict_proba(scaler.transform(df[features].fillna(medians)))[:, 1]


def evaluate(test: pd.DataFrame, rankings: dict[str, np.ndarray], cfg, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = cfg.evaluation
    e = test["error_severity"].to_numpy(float); n = len(test)
    rng = np.random.default_rng(cfg.seed)
    boot_idx = [rng.integers(0, n, n) for _ in range(int(ev["bootstrap_repeats"]))]  # same draws as run_evaluation
    alpha = (1 - float(ev["ci_level"])) / 2
    ci = lambda a: (float(np.nanpercentile(a, 100 * alpha)), float(np.nanpercentile(a, 100 * (1 - alpha))))
    rows, spear = [], []
    for budget in ev["review_budgets"]:
        k = budget_to_k(n, budget)
        rnd = random_metrics(e, k, threshold, int(ev["random_repeats"]), cfg.seed)
        boot = {name: np.array([selection_metrics(s[i], e[i], k, threshold)[0] for i in boot_idx]) for name, s in rankings.items()}
        for name, s in rankings.items():
            ecr, mean_sel, prec = selection_metrics(s, e, k, threshold)
            lo, hi = ci(boot[name]); d_lo, d_hi = ci(boot[name] - k / n); h_lo, h_hi = ci(boot[name] - boot["v1_heuristic"])
            rows.append(dict(budget=budget, k=k, model=name, ecr=ecr, ecr_ci_low=lo, ecr_ci_high=hi, mean_selected_error=mean_sel,
                             precision_at_k=prec, random_ecr=rnd["ecr"], ecr_minus_random=ecr - rnd["ecr"],
                             diff_random_ci_low=d_lo, diff_random_ci_high=d_hi,
                             ecr_minus_v1=ecr - selection_metrics(rankings["v1_heuristic"], e, k, threshold)[0],
                             diff_v1_ci_low=h_lo, diff_v1_ci_high=h_hi))
    for name, s in rankings.items():
        lo, hi = ci(np.array([spearmanr(s[i], e[i]).statistic for i in boot_idx], dtype=float))
        spear.append(dict(model=name, spearman_rho=float(spearmanr(s, e).statistic), ci_low=lo, ci_high=hi, n_tiles=n))
    return pd.DataFrame(rows), pd.DataFrame(spear)


def main() -> int:
    cfg = load_config()
    fm, ev = cfg.raw["fitted_models"], cfg.evaluation
    df = load_table(cfg)
    val = df[df.split == "validation"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)

    print("== Part A: examples (test split, v1 heuristic) ==")
    chosen = save_examples(test, cfg)

    print("\n== Part B: fitted variants (fit on validation only) ==")
    threshold = float(np.percentile(val["error_severity"], ev["high_error_percentile"]))
    tw, tw_obj = tune_weights(val, ev["review_budgets"], float(fm["tuned_weights"]["grid_step"]), cfg.weights)
    v1_obj = float(np.mean([selection_metrics(val[COMPONENTS].to_numpy(float) @ np.array(list(cfg.weights.values())),
                                              val["error_severity"].to_numpy(float), budget_to_k(len(val), b), np.inf)[0]
                            for b in ev["review_budgets"]]))
    print(f"tuned weights {tw} (validation mean ECR {tw_obj:.3f}; v1 weights give {v1_obj:.3f})")
    lr = fm["logistic_regression"]
    models = {}
    for tag, feats in (("logreg_main", lr["features_main"]), ("logreg_exploratory", lr["features_exploratory"])):
        model, scaler, medians, n_pos = fit_logreg(val, feats, threshold, float(lr["C"]), lr["class_weight"])
        models[tag] = (feats, model, scaler, medians)
        coefs = dict(zip(feats, np.round(model.coef_[0], 3)))
        print(f"{tag}: {n_pos}/{len(val)} validation tiles are high-error; standardised coefficients {coefs}")

    rankings = {"v1_heuristic": test["risk_score"].to_numpy(float),
                "tuned_weights": test[COMPONENTS].to_numpy(float) @ np.array([tw["coverage"], tw["connected_region"], tw["shape_irregularity"]])}
    for tag, (feats, model, scaler, medians) in models.items():
        rankings[tag] = predict_logreg(test, feats, model, scaler, medians)

    print("\n== Evaluated ONCE on test (1 − IoU) ==")
    results, spear = evaluate(test, rankings, cfg, threshold)
    m = cfg.metrics_dir
    results.round(4).to_csv(m / "fitted_evaluation_results.csv", index=False)
    spear.round(4).to_csv(m / "fitted_spearman.csv", index=False)
    json.dump(dict(
        note="Fitted on validation tiles only, evaluated once on test. Separate from the v1 heuristic (hand-set weights).",
        high_error_threshold=threshold, tuned_weights=tw, tuned_weights_validation_objective=tw_obj,
        v1_weights_validation_objective=v1_obj,
        logistic_regression={tag: dict(features=feats, coefficients_standardised=dict(zip(feats, model.coef_[0].round(4).tolist())),
                                       intercept=float(model.intercept_[0]))
                             for tag, (feats, model, scaler, medians) in models.items()},
        example_tiles=chosen), open(m / "fitted_models.json", "w"), indent=2)
    print(results.pivot(index="model", columns="budget", values="ecr").round(3).to_string())
    print("random:", results.groupby("budget")["random_ecr"].first().round(3).to_dict())
    print(results[results.budget == 0.2][["model", "ecr", "ecr_ci_low", "ecr_ci_high", "ecr_minus_random", "diff_random_ci_low",
                                          "diff_random_ci_high", "ecr_minus_v1", "diff_v1_ci_low", "diff_v1_ci_high", "precision_at_k"]].round(3).to_string(index=False))
    print(spear.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
