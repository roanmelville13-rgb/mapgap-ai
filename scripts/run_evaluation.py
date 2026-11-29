"""Prioritisation experiment: does ranking by MapGap capture more real error than simple baselines?

PRE-REGISTERED DESIGN (config.yaml -> evaluation; fixed and committed before running on test tiles):
- Tiles: TEST split only (Accra d41d81 + Dar es Salaam, 24 tiles). Validation tiles are used only
  to fix the "high error" threshold (75th percentile of validation error).
- Primary error: tile error = 1 - IoU (shift-corrected predictions vs Open Cities labels).
  Secondary error: FN rate (share of labelled building pixels missed; tiles with no labels = 0).
- Strategies: random review (1000 seeds), coverage only, connected-region only (large-region share),
  shape only (shape irregularity), MapGap combined (v1 risk score), and an ORACLE that ranks by the
  true error (retrospective upper bound, impossible in real use).
- Budgets: 10 / 20 / 30 / 50 % of test tiles.
- Metrics: Error Capture Rate@k, mean error of selected tiles, Precision@k, Spearman correlation.
- Ties: expected value over a random order of tied tiles (mapgap.prioritization "TIE RULE").
- Uncertainty: 95% tile-level bootstrap CIs (2000 resamples). This ignores spatial clustering
  (tiles from one scene are correlated), so the CIs are optimistic (too narrow).
- Missing shape values (no measurable predicted region) rank as 0, the lowest shape evidence.

Outputs: results/metrics/evaluation_results.csv, random_baseline.csv, spearman.csv,
evaluation_summary.json; results/figures/*.png at 300 dpi.

Usage: python scripts/run_evaluation.py   (after run_analysis.py and evaluate_predictions.py)
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from mapgap.config import load_config
from mapgap.prioritization import budget_to_k, random_baseline, selection_weights

ERROR_LABELS = {"error_severity": "tile error (1 − IoU)", "fn_rate": "false-negative rate"}
STRATEGY_LABELS = {"mapgap_combined": "MapGap combined", "coverage_only": "Coverage only",
                   "connected_region_only": "Connected-region only", "shape_only": "Shape only",
                   "oracle": "Oracle (retrospective upper bound)", "random": "Random (1000 seeds)"}


def selection_metrics(scores: np.ndarray, errors: np.ndarray, k: int, threshold: float) -> tuple[float, float, float]:
    """(Error Capture Rate, mean selected error, Precision@k) with the expected-value tie rule."""
    w = selection_weights(pd.Series(scores), k).to_numpy()
    total = errors.sum()
    ecr = float((w * errors).sum() / total) if total > 0 else np.nan
    return ecr, float((w * errors).sum() / k), float((w * (errors >= threshold)).sum() / k)


def random_metrics(errors: np.ndarray, k: int, threshold: float, n_repeats: int, seed: int) -> dict[str, float]:
    """Random review: ECR spread from mapgap.prioritization.random_baseline + mean error / precision."""
    ecr = random_baseline(pd.Series(errors), k / len(errors), n_repeats, seed)  # budget_to_k maps k/n back to k
    rng = np.random.default_rng(seed)
    picks = [rng.permutation(len(errors))[:k] for _ in range(n_repeats)]
    mean_err = np.array([errors[p].mean() for p in picks])
    prec = np.array([(errors[p] >= threshold).mean() for p in picks])
    return dict(ecr=ecr["mean"], ecr_std=ecr["std"], ecr_p05=ecr["p05"], ecr_p95=ecr["p95"],
                mean_selected_error=float(mean_err.mean()), precision_at_k=float(prec.mean()))


def main() -> int:
    cfg = load_config()
    ev = cfg.evaluation
    m = cfg.metrics_dir
    split = pd.read_csv(cfg.processed_dir / "split.csv")
    scores = pd.read_csv(m / "risk_scores.csv")[["tile_id", "risk_score"]]
    feats = pd.read_csv(m / "features.csv")
    errs = pd.read_csv(m / "tile_metrics.csv")[["tile_id", "iou", "error_severity", "fn_rate"]]
    df = (split.merge(scores, on="tile_id").merge(feats, on=["tile_id", "scene_id", "region"]).merge(errs, on="tile_id"))
    df["fn_rate"] = df["fn_rate"].fillna(0.0)  # no labelled buildings -> nothing to miss
    df["shape_irregularity"] = df["shape_irregularity"].fillna(0.0)  # pre-registered: missing shape ranks lowest
    if len(df) != len(split):
        print("Some tiles are missing scores, features or metrics", file=sys.stderr); return 1

    val, test = df[df.split == "validation"], df[df.split == ev["eval_split"]].reset_index(drop=True)
    n = len(test)
    rng = np.random.default_rng(cfg.seed)
    boot_idx = [rng.integers(0, n, n) for _ in range(int(ev["bootstrap_repeats"]))]
    alpha = (1 - float(ev["ci_level"])) / 2
    ci = lambda a: (float(np.nanpercentile(a, 100 * alpha)), float(np.nanpercentile(a, 100 * (1 - alpha))))
    strategies = dict(ev["strategies"])

    rows, random_rows, spear_rows, thresholds = [], [], [], {}
    for metric in (ev["primary_metric"], ev["secondary_metric"]):
        thr = float(np.percentile(val[metric], ev["high_error_percentile"]))
        thresholds[metric] = thr
        e = test[metric].to_numpy(dtype=float)
        ranked = {name: test[col].to_numpy(dtype=float) for name, col in strategies.items()}
        ranked["oracle"] = e
        for budget in ev["review_budgets"]:
            k = budget_to_k(n, budget)
            rnd = random_metrics(e, k, thr, int(ev["random_repeats"]), cfg.seed)
            random_rows.append(dict(metric=metric, budget=budget, k=k, **rnd))
            boot = {name: [] for name in ranked}
            for idx in boot_idx:
                for name, s in ranked.items():
                    boot[name].append(selection_metrics(s[idx], e[idx], k, thr)[0])
            boot = {name: np.array(v) for name, v in boot.items()}
            for name, s in ranked.items():
                ecr, mean_sel, prec = selection_metrics(s, e, k, thr)
                lo, hi = ci(boot[name])
                d_lo, d_hi = ci(boot[name] - k / n)  # expected random ECR is exactly k/n
                row = dict(metric=metric, budget=budget, k=k, strategy=name, ecr=ecr, ecr_ci_low=lo, ecr_ci_high=hi,
                           mean_selected_error=mean_sel, precision_at_k=prec, high_error_threshold=thr,
                           ecr_minus_random=ecr - rnd["ecr"], diff_random_ci_low=d_lo, diff_random_ci_high=d_hi)
                if name != "coverage_only":
                    c_lo, c_hi = ci(boot[name] - boot["coverage_only"])
                    row.update(ecr_minus_coverage=ecr - selection_metrics(ranked["coverage_only"], e, k, thr)[0],
                               diff_coverage_ci_low=c_lo, diff_coverage_ci_high=c_hi)
                rows.append(row)
        for name, s in ranked.items():
            if name == "oracle":
                continue
            rho = spearmanr(s, e).statistic
            boots = [spearmanr(s[idx], e[idx]).statistic for idx in boot_idx]
            lo, hi = ci(np.array(boots, dtype=float))
            spear_rows.append(dict(metric=metric, strategy=name, spearman_rho=float(rho), ci_low=lo, ci_high=hi, n_tiles=n))

    results = pd.DataFrame(rows); randoms = pd.DataFrame(random_rows); spear = pd.DataFrame(spear_rows)
    results.round(4).to_csv(m / "evaluation_results.csv", index=False)
    randoms.round(4).to_csv(m / "random_baseline.csv", index=False)
    spear.round(4).to_csv(m / "spearman.csv", index=False)

    prim = ev["primary_metric"]
    at20 = results[(results.metric == prim) & (results.budget == 0.2)].set_index("strategy")
    r20 = randoms[(randoms.metric == prim) & (randoms.budget == 0.2)].iloc[0]
    summary = dict(
        note="Real data. Test split only. Pre-registered primary metric: 1 - IoU. Bootstrap CIs are tile-level and ignore spatial clustering.",
        n_tiles=int(len(df)), n_evaluated=int(n), eval_scenes=sorted(test.scene_id.unique().tolist()),
        mean_iou=round(float(test["iou"].mean()), 3), mean_risk_score=round(float(test["risk_score"].mean()), 1),
        ecr_20=round(float(at20.loc["mapgap_combined", "ecr"]), 3), ecr_20_random=round(float(r20["ecr"]), 3),
        ecr_20_coverage=round(float(at20.loc["coverage_only", "ecr"]), 3), ecr_20_oracle=round(float(at20.loc["oracle", "ecr"]), 3),
        improvement_vs_random=round(float(at20.loc["mapgap_combined", "ecr"] - r20["ecr"]), 3),
        improvement_vs_random_ci=[round(at20.loc["mapgap_combined", "diff_random_ci_low"], 3), round(at20.loc["mapgap_combined", "diff_random_ci_high"], 3)],
        high_error_thresholds={k: round(v, 4) for k, v in thresholds.items()},
    )
    (m / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 200)
    for metric in (ev["primary_metric"], ev["secondary_metric"]):
        print(f"\n=== {ERROR_LABELS[metric]} (high-error threshold {thresholds[metric]:.3f}) ===")
        t = results[results.metric == metric].pivot(index="strategy", columns="budget", values="ecr")
        t.loc["random"] = randoms[randoms.metric == metric].set_index("budget")["ecr"]
        print("Error Capture Rate@k:\n" + t.round(3).to_string())
        print(results[(results.metric == metric) & (results.budget == 0.2)][
            ["strategy", "ecr", "ecr_ci_low", "ecr_ci_high", "mean_selected_error", "precision_at_k",
             "ecr_minus_random", "diff_random_ci_low", "diff_random_ci_high", "ecr_minus_coverage",
             "diff_coverage_ci_low", "diff_coverage_ci_high"]].round(3).to_string(index=False))
        print("Spearman:\n" + spear[spear.metric == metric].round(3).to_string(index=False))

    make_figures(test, results, randoms, spear, cfg, thresholds)
    return 0


def make_figures(test, results, randoms, spear, cfg, thresholds) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ev = cfg.evaluation; prim, sec = ev["primary_metric"], ev["secondary_metric"]
    out = cfg.results_dir / "figures"; out.mkdir(parents=True, exist_ok=True)
    colors = {"mapgap_combined": "#0f766e", "coverage_only": "#2563eb", "connected_region_only": "#9333ea",
              "shape_only": "#d97706", "oracle": "#111827", "random": "#6b7280"}
    tag = f"Real data: test split ({len(test)} tiles, {', '.join(sorted(test.scene_id.unique()))})."
    n = len(test)

    # 1. capture curves (expected ECR at every k), primary and secondary
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric in zip(axes, (prim, sec)):
        e = test[metric].to_numpy(dtype=float)
        ks = np.arange(1, n + 1); x = 100 * ks / n
        rng = np.random.default_rng(cfg.seed)
        rand = np.array([np.cumsum(e[rng.permutation(n)]) / e.sum() for _ in range(int(ev["random_repeats"]))])
        ax.fill_between(np.r_[0, x], np.r_[0, np.percentile(rand, 5, axis=0)], np.r_[0, np.percentile(rand, 95, axis=0)],
                        color=colors["random"], alpha=0.2, label="Random: 5–95% range")
        ax.plot(np.r_[0, x], np.r_[0, rand.mean(axis=0)], color=colors["random"], ls=":", label="Random: mean")
        series = {name: test[col].to_numpy(dtype=float) for name, col in ev["strategies"].items()}
        series["oracle"] = e
        for name, s in series.items():
            y = [selection_metrics(s, e, k, thresholds[metric])[0] for k in ks]
            ax.plot(np.r_[0, x], np.r_[0, y], color=colors[name], lw=2.4 if name == "mapgap_combined" else 1.4,
                    ls="--" if name == "oracle" else "-", label=STRATEGY_LABELS[name])
        for b in ev["review_budgets"]:
            ax.axvline(100 * b, color="#e5e7eb", lw=0.8, zorder=0)
        ax.set(xlabel="Tiles reviewed (% of test tiles)", ylabel="Error Capture Rate (share of total error found)",
               title=f"Error captured vs review effort: {ERROR_LABELS[metric]}", xlim=(0, 100), ylim=(0, 1.02))
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Error Capture Rate curves. " + tag + " Ties use the expected value over random tie order.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out / "capture_curve.png", dpi=300); plt.close(fig)

    # 2. bar chart at 20% with bootstrap CIs
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    order = ["random", "coverage_only", "connected_region_only", "shape_only", "mapgap_combined", "oracle"]
    for ax, metric in zip(axes, (prim, sec)):
        r = results[(results.metric == metric) & (results.budget == 0.2)].set_index("strategy")
        rnd = randoms[(randoms.metric == metric) & (randoms.budget == 0.2)].iloc[0]
        vals, lo, hi = [], [], []
        for name in order:
            if name == "random":
                vals.append(rnd.ecr); lo.append(rnd.ecr - rnd.ecr_p05); hi.append(rnd.ecr_p95 - rnd.ecr)
            else:
                vals.append(r.loc[name, "ecr"]); lo.append(r.loc[name, "ecr"] - r.loc[name, "ecr_ci_low"]); hi.append(r.loc[name, "ecr_ci_high"] - r.loc[name, "ecr"])
        bars = ax.bar(range(len(order)), vals, yerr=[lo, hi], capsize=4, color=[colors[o] for o in order], alpha=0.9)
        bars[-1].set_hatch("//"); bars[-1].set_alpha(0.5)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(order)), [STRATEGY_LABELS[o].replace(" (", "\n(") for o in order], fontsize=8, rotation=20)
        ax.set(ylabel="Error Capture Rate @ 20%", title=f"Review budget 20% (k = {budget_to_k(n, 0.2)} tiles): {ERROR_LABELS[metric]}", ylim=(0, 1))
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Error bars: 95% tile-level bootstrap CI (random: 5–95% of 1000 seeds). Oracle is a retrospective upper bound. " + tag, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out / "bar_chart_20pct.png", dpi=300); plt.close(fig)

    # 3. risk score vs actual error
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for sid, g in test.groupby("scene_id"):
        ax.scatter(g["risk_score"], g[prim], label=sid, s=40, alpha=0.8)
    rho = spear[(spear.metric == prim) & (spear.strategy == "mapgap_combined")].iloc[0]
    ax.set(xlabel="MapGap risk score (0–100, review priority, not a probability)", ylabel=ERROR_LABELS[prim],
           title=f"Risk score vs actual error (Spearman ρ = {rho.spearman_rho:.2f}, 95% CI {rho.ci_low:.2f} to {rho.ci_high:.2f})")
    ax.title.set_fontsize(9); ax.legend(title="scene"); ax.grid(alpha=0.3)
    fig.text(0.5, 0.005, tag, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out / "risk_vs_error.png", dpi=300); plt.close(fig)

    # 4. error by predicted building coverage
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for sid, g in test.groupby("scene_id"):
        ax.scatter(100 * g["coverage"], g[prim], label=sid, s=40, alpha=0.8)
    rho_c = spear[(spear.metric == prim) & (spear.strategy == "coverage_only")].iloc[0]
    ax.set(xlabel="Predicted building coverage (% of tile)", ylabel=ERROR_LABELS[prim],
           title=f"Error by predicted building coverage (Spearman ρ = {rho_c.spearman_rho:.2f}, 95% CI {rho_c.ci_low:.2f} to {rho_c.ci_high:.2f})")
    ax.title.set_fontsize(9); ax.legend(title="scene"); ax.grid(alpha=0.3)
    fig.text(0.5, 0.005, tag + " Coverage = predicted pixels / tile pixels (not building density).", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out / "error_by_coverage.png", dpi=300); plt.close(fig)
    print(f"\nWrote figures to {out}")


if __name__ == "__main__":
    sys.exit(main())
