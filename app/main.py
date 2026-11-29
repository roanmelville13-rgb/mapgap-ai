"""MapGap AI Streamlit app: six pages that display saved results.

Run from the repo root (so ``.streamlit/config.toml`` is used): ``streamlit run app/main.py``

UI code only. All loading, explanations and image compositing live in ``mapgap.app_data``.
The app never computes or hardcodes experimental numbers: every statistic is read from
``results/`` and a missing file shows an empty state. Scores are always called "review priority",
never confirmed errors. Ground-truth views appear only when evaluation mode is on.
"""

from __future__ import annotations

import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from mapgap.app_data import (COMPONENTS, ERROR_LABELS, FITTED_LABELS, PALETTE, STRATEGY_LABELS, compare_to_random,
                             component_breakdown, display_order, explain_tile, load_results, load_tile_layers,
                             load_tile_table, markdown_section, overlay_errors, overlay_mask, priority_band)
from mapgap.config import REPO_ROOT, load_config

PAGES = ["Overview", "Map Explorer", "Risk Analysis", "Review Queue", "Evaluation", "About the Research"]
P = PALETTE

st.set_page_config(page_title="MapGap AI", page_icon="🗺️", layout="wide")
st.markdown(f"""
<style>
  h1, h2, h3 {{ color: {P['navy']}; letter-spacing: -0.01em; }}
  .mg-tagline {{ color: {P['teal']}; font-size: 1.15rem; font-weight: 600; margin-top: -0.6rem; }}
  .mg-badge {{ display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px; color: white;
               font-weight: 600; font-size: 0.85rem; }}
  .mg-score {{ font-size: 2.6rem; font-weight: 700; color: {P['navy']}; line-height: 1.1; }}
  .mg-card {{ background: {P['light']}; border-radius: 10px; padding: 0.9rem 1rem; height: 100%; }}
  .mg-card b {{ color: {P['navy']}; }}
  .mg-legend span.sw {{ display: inline-block; width: 0.9rem; height: 0.9rem; border-radius: 3px;
                        vertical-align: middle; margin: 0 0.35rem 0 0.9rem; border: 1px solid #0003; }}
  .mg-note {{ color: {P['gray']}; font-size: 0.85rem; }}
  [data-testid="stMetricValue"] {{ color: {P['navy']}; }}
</style>""", unsafe_allow_html=True)

config = load_config()
APP = config.raw.get("app", {})
BANDS = APP.get("priority_bands", {"high": 70, "medium": 40})
FINDINGS = config.results_dir / "FINDINGS.md"
EXAMPLES = config.results_dir / "examples"
FIGURES = config.results_dir / "figures"


def _results_stamp() -> tuple:
    """Modification times of the metrics files, so the cache refreshes when results are re-run."""
    folder = config.metrics_dir
    return tuple(sorted((p.name, p.stat().st_mtime) for p in folder.glob("*"))) if folder.is_dir() else ()


@st.cache_data(show_spinner=False)
def cached_results(results_dir: str, stamp: tuple) -> dict:
    return load_results(results_dir)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_layers(tile_id: str, data_dir: str) -> dict:
    return load_tile_layers(tile_id, data_dir)


results = cached_results(str(config.results_dir), _results_stamp())
table = load_tile_table(results, config.processed_dir / "tiles.csv")
summary = results["evaluation_summary"]
scoring = results["risk_scoring_config"]


# ---------------------------------------------------------------- small UI helpers
def empty_state(what: str, command: str) -> None:
    st.info(f"**{what} not available yet.** The file it needs has not been created. "
            f"Run `{command}` from the repo root, then reload this page.")


def badge(score: float) -> str:
    label, color = priority_band(score, BANDS)
    return f'<span class="mg-badge" style="background:{color}">{label}</span>'


def legend(items: list[tuple[str, str]]) -> None:
    html = "".join(f'<span class="sw" style="background:{c}"></span>{t}' for t, c in items)
    st.markdown(f'<div class="mg-legend">{html}</div>', unsafe_allow_html=True)


def tile_picker(label: str) -> str | None:
    """Tile selector shared by pages through ``st.session_state.selected_tile``."""
    if table is None:
        return None
    ordered = display_order(table)
    options = ordered["tile_id"].tolist()
    current = st.session_state.get("selected_tile", options[0])
    labels = {r.tile_id: f"{r.tile_id}  ·  priority {r.risk_score:.0f}  ·  {r.split}" for r in ordered.itertuples()}
    choice = st.selectbox(label, options, index=options.index(current) if current in options else 0,
                          format_func=labels.get)
    st.session_state.selected_tile = choice
    return choice


def go_to(page: str, tile_id: str | None = None) -> None:
    """Button callback: switch page (and tile) before the sidebar radio is drawn."""
    st.session_state.page = page
    if tile_id is not None:
        st.session_state.selected_tile = tile_id


def fmt_ci(lo: float, hi: float, digits: int = 3) -> str:
    return f"{lo:+.{digits}f} to {hi:+.{digits}f}"


def show_image(path: Path, caption: str) -> None:
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"Missing: `{path.relative_to(REPO_ROOT)}`")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## MAPGAP AI")
    st.caption("Finding the buildings that AI misses.")
    page = st.radio("Page", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    evaluation_mode = st.toggle("Evaluation mode", key="evaluation_mode",
                                help="Shows ground-truth labels and verified error. Available only because this "
                                     "research dataset has manual labels; real use would not have them.")
    if evaluation_mode:
        st.caption("Ground truth visible. Verified errors are computed against Open Cities labels.")
    st.divider()
    st.caption("Experimental research prototype, not a production humanitarian mapping system. "
               "Scores are **review priorities**, not confirmed errors.")


# ---------------------------------------------------------------- pages
def page_overview() -> None:
    st.title("MAPGAP AI")
    st.markdown('<div class="mg-tagline">Finding the buildings that AI misses.</div>', unsafe_allow_html=True)
    st.write("MapGap AI analyzes automated building-footprint predictions and prioritizes areas that may "
             "benefit from human verification.")

    if summary is None:
        empty_state("Project statistics", "python scripts/run_evaluation.py")
    else:
        c = st.columns(3)
        c[0].metric("Image tiles", summary["n_tiles"], help="All tiles in the study (validation + test).")
        c[1].metric("Evaluated tiles (test split)", summary["n_evaluated"],
                    help="Held-out scenes: " + ", ".join(summary.get("eval_scenes", [])))
        c[2].metric("Mean segmentation IoU (test)", f"{summary['mean_iou']:.3f}",
                    help="Intersection over Union between Google Open Buildings and Open Cities labels, per tile.")
        c = st.columns(3)
        c[0].metric("Mean review priority (test)", f"{summary['mean_risk_score']:.1f} / 100")
        c[1].metric("Error Capture Rate @ 20%", f"{summary['ecr_20']:.3f}",
                    help="Share of all tile error found by reviewing the 20% highest-priority tiles.")
        diff, ci = summary["improvement_vs_random"], summary["improvement_vs_random_ci"]
        c[2].metric(f"Difference vs random review (random = {summary['ecr_20_random']:.3f})", f"{diff:+.3f}",
                    help=f"Error Capture Rate @ 20%, MapGap minus random. 95% bootstrap CI {fmt_ci(*ci)}.")
        st.markdown(f"""<div class="mg-card"><b>Main result on held-out test tiles.</b> Reviewing the top 20% of tiles by
        MapGap review priority found {100 * summary['ecr_20']:.1f}% of the total tile error, versus
        {100 * summary['ecr_20_random']:.1f}% for random review (oracle upper bound {100 * summary['ecr_20_oracle']:.1f}%).
        The difference is <b>{compare_to_random(diff, ci)}</b>.</div>""", unsafe_allow_html=True)

    st.subheader("How it works")
    steps = [("1. Aerial tile", "128 m × 128 m drone image at 0.25 m per pixel."),
             ("2. AI predictions", "Building outlines from Google Open Buildings v3 (an existing model; we train nothing)."),
             ("3. Features", "Measured from the predictions only: coverage, connected regions, shape irregularity."),
             ("4. Review priority", "Weighted 0–100 score with an explanation of each component."),
             ("5. Check", "Ranked queue for reviewers; tested against manual labels on held-out cities.")]
    for col, (title, text) in zip(st.columns(5), steps):
        col.markdown(f'<div class="mg-card"><b>{title}</b><br><span class="mg-note">{text}</span></div>',
                     unsafe_allow_html=True)
    st.write("")
    st.caption("A high review priority means \"look here first\". It is not a probability of error and not a "
               "confirmed mistake. Ground truth is never used to compute the score.")


def page_map_explorer() -> None:
    st.title("Map Explorer")
    if table is None:
        empty_state("Tiles", "python scripts/run_analysis.py")
        return
    tile_id = tile_picker("Tile")
    row = table.set_index("tile_id").loc[tile_id]
    layers = cached_layers(tile_id, str(config.data_dir))
    if layers["image"] is None:
        empty_state("Aerial imagery for this tile",
                    "python scripts/prepare_dataset.py && python scripts/prepare_predictions.py")
        return

    views = ["Aerial image", "AI predictions"]
    if evaluation_mode:
        views += ["Ground truth", "Errors (TP / FP / FN)"]
    if st.session_state.get("view") not in views:
        st.session_state.view = "AI predictions"
    controls = st.columns([3, 2])
    view = controls[0].radio("View", views, key="view", horizontal=True)
    opacity = controls[1].slider("Overlay opacity", 0.0, 1.0, float(APP.get("default_opacity", 0.45)), 0.05,
                                 disabled=view == "Aerial image")
    if not evaluation_mode:
        st.caption("Turn on **Evaluation mode** in the sidebar to see ground-truth and error views.")

    image, pred, gt = layers["image"], layers["prediction"], layers["ground_truth"]
    shown, legend_items, note = image, [], ""
    if view == "AI predictions":
        if pred is None:
            st.warning("No prediction mask saved for this tile. Run `python scripts/prepare_predictions.py`.")
        else:
            shown, legend_items = overlay_mask(image, pred, P["teal"], opacity), [("AI-predicted building", P["teal"])]
    elif view == "Ground truth":
        if gt is None:
            st.warning("No ground-truth mask saved for this tile.")
        else:
            shown = overlay_mask(image, gt, P["gt_blue"], opacity)
            legend_items = [("Manually labelled building (Open Cities)", P["gt_blue"])]
            note = "Labels were drawn on 2017–2019 drone imagery and miss some visible buildings."
    elif view.startswith("Errors"):
        if gt is None or pred is None:
            st.warning("Both prediction and ground-truth masks are needed for the error view.")
        else:
            shown = overlay_errors(image, pred, gt, opacity)
            legend_items = [("True positive (both)", P["tp"]), ("False positive (predicted, not labelled)", P["fp"]),
                            ("False negative (labelled, not predicted)", P["fn"])]
            note = ("Some orange areas are real buildings missing from the labels, and paired orange/red edges can be "
                    "leftover misalignment, so not every coloured pixel is a model mistake.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.image(shown, width="stretch", caption=f"{tile_id} · {view} · 128 m × 128 m")
        if legend_items:
            legend(legend_items)
        if note:
            st.caption(note)
    with right:
        st.markdown(f'<div class="mg-score">{row.risk_score:.0f}<span style="font-size:1.1rem"> / 100</span></div>'
                    f'Review priority &nbsp;{badge(row.risk_score)}', unsafe_allow_html=True)
        st.write("")
        if scoring is not None:
            st.write(explain_tile(row, scoring)[0])
        st.button("See the full breakdown in Risk Analysis →", on_click=go_to, args=("Risk Analysis",))
        scene = f"{row.region} {row.scene_id}" if "region" in row and pd.notna(row.region) else row.scene_id
        facts = {"Scene": scene, "Split": row.split, "Rank in split (display order)": f"{int(row.rank_in_split)}",
                 "Predicted building coverage": f"{100 * row.coverage_value:.0f}%"}
        if "image_date" in row and pd.notna(row.image_date):
            facts["Image date"] = row.image_date
        if "image_licence" in row and pd.notna(row.image_licence):
            facts["Licences"] = f"imagery {row.image_licence}, labels {row.label_licence}"
        st.table(pd.DataFrame(facts.items(), columns=["Detail", "Value"]).set_index("Detail"))
        if evaluation_mode and "iou" in row and pd.notna(row.iou):
            st.markdown("**Verified against ground truth**")
            c = st.columns(3)
            c[0].metric("IoU", f"{row.iou:.2f}")
            c[1].metric("Tile error (1 − IoU)", f"{row.error_severity:.2f}")
            c[2].metric("FN rate", f"{row.fn_rate:.2f}" if pd.notna(row.fn_rate) else "n/a",
                        help="False-negative rate: share of labelled building pixels missed. n/a when the tile has no labelled buildings.")


def page_risk_analysis() -> None:
    st.title("Risk Analysis")
    if table is None or scoring is None:
        empty_state("Risk scores", "python scripts/run_analysis.py")
        return
    tile_id = tile_picker("Tile to explain")
    row = table.set_index("tile_id").loc[tile_id]
    breakdown = component_breakdown(row, scoring)

    top = st.columns([2, 3], gap="large")
    with top[0]:
        st.markdown(f'Overall Review Priority<div class="mg-score">{row.risk_score:.0f}/100</div>{badge(row.risk_score)}',
                    unsafe_allow_html=True)
        st.write("")
        st.caption(f"Rank {int(row.rank_in_split)} in the {row.split} split (display order, ties by tile ID). "
                   f"{int(row.tie_group_size)} tile(s) share this exact score.")
    with top[1]:
        st.markdown("**Points per component** (bar = share of that component's maximum)")
        for item in breakdown.itertuples():
            share = 0 if item.max_points == 0 else 100 * item.points / item.max_points
            st.markdown(
                f'<div style="margin:0.35rem 0 0.6rem 0"><div style="display:flex;justify-content:space-between">'
                f'<span>{item.label}</span><span><b>{item.points:.1f}</b> / {item.max_points:.0f}</span></div>'
                f'<div style="background:#E5E7EB;border-radius:6px;height:14px">'
                f'<div style="width:{share:.1f}%;background:{P["orange"]};height:14px;border-radius:6px"></div></div></div>',
                unsafe_allow_html=True)

    st.subheader("Why this tile got this priority")
    for sentence in explain_tile(row, scoring):
        st.markdown(f"- {sentence}")
    st.caption("Prediction uncertainty is not included: the prediction source gives per-building confidence, "
               "not per-pixel probability maps.")

    st.subheader("Component details")
    shown = breakdown.rename(columns={"label": "Component", "measured": "Measured value",
                                      "validation_low": "Validation 5th pct", "validation_high": "Validation 95th pct",
                                      "points": "Points", "max_points": "Max points"})
    st.dataframe(shown[["Component", "Measured value", "Validation 5th pct", "Validation 95th pct", "Points", "Max points"]],
                 hide_index=True, width="stretch",
                 column_config={"Points": st.column_config.NumberColumn(format="%.1f"),
                                "Max points": st.column_config.NumberColumn(format="%.0f")})
    st.caption("Bounds were fitted on the validation scenes only and frozen before testing. Values outside them are "
               "clipped, which is why several dense test tiles score exactly 100.")

    st.info("This describes what the AI prediction looks like. It does **not** mean MapGap found an error here; "
            "only a comparison with ground truth can show that.")
    if evaluation_mode and pd.notna(row.get("error_severity")):
        st.markdown(f"**Verified against ground truth (evaluation mode):** tile error (1 − IoU) = "
                    f"{row.error_severity:.2f}, IoU = {row.iou:.2f}.")
    if summary is not None:
        verdict = compare_to_random(summary["improvement_vs_random"], summary["improvement_vs_random_ci"])
        st.caption(f"Context: on held-out test tiles, ranking by this score was {verdict} (see Evaluation).")


def page_review_queue() -> None:
    st.title("Review Queue")
    if table is None:
        empty_state("Review queue", "python scripts/run_analysis.py")
        return
    st.write("Tiles ordered by review priority. Reviewers would open tiles from the top until their time runs out.")
    f = st.columns([2, 2, 2, 2])
    splits = sorted(table.split.unique())
    chosen_splits = f[0].multiselect("Split", splits, default=splits)
    scenes = sorted(table[table.split.isin(chosen_splits)].scene_id.unique())
    chosen_scenes = f[1].multiselect("Scene", scenes, default=scenes)
    min_score = f[2].slider("Minimum review priority", 0, 100, 0)
    search = f[3].text_input("Tile ID contains", "")

    queue = table[table.split.isin(chosen_splits) & table.scene_id.isin(chosen_scenes)]
    if queue.empty:
        st.warning("No tiles match these filters.")
        return
    queue = display_order(queue)
    n_inspect = st.slider("How many high-priority tiles to inspect", 1, len(queue),
                          min(len(queue), max(1, math.ceil(0.2 * len(queue)))),
                          help="The review budget, counted in tiles. Default: 20% of the filtered tiles.")
    queue["inspect"] = queue["rank"] <= n_inspect
    queue = queue[(queue.risk_score >= min_score) & queue.tile_id.str.contains(search.strip(), regex=False)]
    if queue.empty:
        st.warning("No tiles match these filters.")
        return

    cols = {"rank": "Rank", "tile_id": "Tile ID", "risk_score": "Review priority", "coverage_value": "Coverage (%)",
            "largest_region_m2": "Largest region (m²)", "shape_irregularity_value": "Shape irregularity",
            "inspect": "Inspect"}
    if evaluation_mode and "error_severity" in queue:
        cols["error_severity"] = "Verified error (1 − IoU)"
    view = queue.assign(coverage_value=100 * queue.coverage_value)[list(cols)].rename(columns=cols)
    event = st.dataframe(
        view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", height=420,
        column_config={
            "Rank": st.column_config.NumberColumn(width="small"),
            "Review priority": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f",
                                                               color=P["orange"], help="0–100 review priority, not a probability of error."),
            "Coverage (%)": st.column_config.NumberColumn(format="%.0f", help="Share of the tile predicted as building."),
            "Largest region (m²)": st.column_config.NumberColumn(format="%.0f", help="Largest connected predicted region."),
            "Shape irregularity": st.column_config.NumberColumn(format="%.2f", help="0 = compact outlines, 1 = very irregular."),
            "Verified error (1 − IoU)": st.column_config.NumberColumn(format="%.2f", help="Computed against ground truth."),
            "Inspect": st.column_config.CheckboxColumn(width="small", help="Inside the top-N inspection budget chosen above."),
        })
    st.caption("Click a column header to sort, and a row to choose a tile. Ties are listed by tile ID for display only. "
               + ("Verified error is shown because evaluation mode is on." if evaluation_mode else
                  "Turn on evaluation mode to add the verified error column."))

    selected = event.selection.rows if event is not None and event.selection else []
    picked = view.iloc[selected[0]]["Tile ID"] if selected else None
    a = st.columns([2, 2, 3])
    a[0].button("Inspect in Map Explorer", on_click=go_to, args=("Map Explorer", picked), disabled=picked is None,
                type="primary")
    a[1].button("Explain in Risk Analysis", on_click=go_to, args=("Risk Analysis", picked), disabled=picked is None)
    a[2].download_button("Download this queue (CSV)", view.to_csv(index=False), "mapgap_review_queue.csv", "text/csv")
    st.caption("\"Inspect\" opens the tile for visual review. MapGap does not edit or submit anything to OpenStreetMap.")


def page_evaluation() -> None:
    st.title("Evaluation")
    ev, rand = results["evaluation_results"], results["random_baseline"]
    if ev is None or rand is None:
        empty_state("Evaluation results", "python scripts/run_evaluation.py")
        return
    s = summary or {}
    with st.expander("How to read these results (methodology)", expanded=False):
        thr = s.get("high_error_thresholds", {})
        st.markdown(f"""
- **Test split:** {s.get('n_evaluated', '?')} tiles from scenes never used to fit anything
  ({", ".join(s.get("eval_scenes", []))}). The score's normalisation was fitted on separate validation scenes.
- **Tile error (primary):** 1 − IoU between AI prediction and manual labels. **False-negative rate (secondary):**
  share of labelled building pixels the AI missed.
- **Error Capture Rate @ k%:** review the top k% of tiles by a method's score and add up their error, divided by the
  total error of all test tiles. Higher is better. Random review finds about k% on average.
- **Mean selected error:** average error of the reviewed tiles. **Precision@k:** share of reviewed tiles with error
  at or above the high-error threshold fixed on validation ({thr.get('error_severity', float('nan')):.3f} for 1 − IoU,
  {thr.get('fn_rate', float('nan')):.3f} for FN rate).
- **Random:** 1000 random review orders. **Oracle:** ranks by the true error, an upper bound impossible in practice.
- **Spearman ρ:** rank correlation between score and error over all test tiles.
- **95% CIs:** tile-level bootstrap (2000 resamples). They ignore spatial clustering, so real uncertainty is larger.
- **Ties:** tied scores count as a random order among the tied tiles (expected value), so tie order cannot help any method.
""")
    metric = st.radio("Error measure", list(ERROR_LABELS), format_func=ERROR_LABELS.get, horizontal=True)
    e, r = ev[ev.metric == metric], rand[rand.metric == metric]

    st.subheader("MapGap versus random review")
    m20 = e[(e.strategy == "mapgap_combined") & (e.budget.round(2) == 0.2)]
    r20 = r[r.budget.round(2) == 0.2]
    if not m20.empty and not r20.empty:
        m20, r20 = m20.iloc[0], r20.iloc[0]
        c = st.columns(3)
        c[0].metric("MapGap ECR @ 20%", f"{m20.ecr:.3f}", help=f"95% CI {m20.ecr_ci_low:.3f}–{m20.ecr_ci_high:.3f}")
        c[1].metric("Random ECR @ 20%", f"{r20.ecr:.3f}", help=f"5–95% range {r20.ecr_p05:.3f}–{r20.ecr_p95:.3f}")
        c[2].metric("Difference", f"{m20.ecr_minus_random:+.3f}",
                    help=f"95% CI {fmt_ci(m20.diff_random_ci_low, m20.diff_random_ci_high)}")
        st.markdown(f"At a 20% budget ({int(m20.k)} tiles), MapGap is "
                    f"**{compare_to_random(m20.ecr_minus_random, (m20.diff_random_ci_low, m20.diff_random_ci_high))}**.")

    st.subheader("Performance comparison")
    keep = ["strategy", "budget", "ecr", "ecr_ci_low", "ecr_ci_high"]
    curves = pd.concat([e[keep], r.assign(strategy="random", ecr_ci_low=r.ecr_p05, ecr_ci_high=r.ecr_p95)[keep]])
    curves["Method"] = curves.strategy.map(STRATEGY_LABELS).fillna(curves.strategy)
    curves["Budget (%)"] = (100 * curves.budget).round().astype(int)
    order = [STRATEGY_LABELS[k] for k in ["mapgap_combined", "coverage_only", "connected_region_only", "shape_only",
                                          "random", "oracle"] if k in set(curves.strategy)]
    palette = {STRATEGY_LABELS["mapgap_combined"]: P["orange"], STRATEGY_LABELS["coverage_only"]: P["teal"],
               STRATEGY_LABELS["connected_region_only"]: "#0EA5E9", STRATEGY_LABELS["shape_only"]: "#8B5CF6",
               STRATEGY_LABELS["random"]: P["gray"], STRATEGY_LABELS["oracle"]: P["navy"]}
    scale = alt.Scale(domain=order, range=[palette[o] for o in order])
    left, right = st.columns(2, gap="large")
    with left:
        line = alt.Chart(curves).mark_line(point=True).encode(
            x=alt.X("Budget (%):Q", title="Tiles reviewed (% of test tiles)"),
            y=alt.Y("ecr:Q", title="Error Capture Rate", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Method:N", scale=scale, sort=order,
                            legend=alt.Legend(orient="bottom", columns=2, title=None, labelLimit=300)),
            strokeDash=alt.condition(alt.datum.strategy == "random", alt.value([4, 3]), alt.value([1, 0])),
            tooltip=["Method", "Budget (%)", alt.Tooltip("ecr:Q", format=".3f")]).properties(height=340)
        st.altair_chart(line, width="stretch", height=440)
    with right:
        budget = st.select_slider("Budget for bar chart", sorted(curves["Budget (%)"].unique()), value=20,
                                  format_func=lambda b: f"{b}%")
        b = curves[curves["Budget (%)"] == budget]
        base = alt.Chart(b).encode(y=alt.Y("Method:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
        bars = base.mark_bar().encode(x=alt.X("ecr:Q", title=f"Error Capture Rate @ {budget}%",
                                              scale=alt.Scale(domain=[0, 1])),
                                      color=alt.Color("Method:N", scale=scale, legend=None),
                                      tooltip=["Method", alt.Tooltip("ecr:Q", format=".3f")])
        err = base.mark_rule(color=P["navy"], strokeWidth=2).encode(x="ecr_ci_low:Q", x2="ecr_ci_high:Q")
        st.altair_chart((bars + err).properties(height=300), width="stretch", height=360)
        st.caption("Dark lines: 95% bootstrap CI (random: 5–95% range over 1000 orders).")
    pivot = curves.pivot_table(index="Method", columns="Budget (%)", values="ecr").reindex(order)
    pivot.columns = [f"ECR @ {c}%" for c in pivot.columns]
    st.dataframe(pivot.style.format("{:.3f}"), width="stretch")

    sp = results["spearman"]
    if sp is not None:
        st.subheader("Does a higher score mean more error?")
        t = sp[sp.metric == metric].assign(Method=lambda d: d.strategy.map(STRATEGY_LABELS))
        st.dataframe(t[["Method", "spearman_rho", "ci_low", "ci_high", "n_tiles"]].rename(
            columns={"spearman_rho": "Spearman ρ", "ci_low": "CI low", "ci_high": "CI high", "n_tiles": "Tiles"}),
            hide_index=True, width="stretch",
            column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["Spearman ρ", "CI low", "CI high"]})

    st.subheader("Segmentation accuracy of the AI predictions")
    ps = results["prediction_summary"]
    if ps is None:
        empty_state("Prediction accuracy", "python scripts/evaluate_predictions.py")
    else:
        def acc_row(name: str, v: dict) -> dict:
            c = v["shift_corrected"]
            return {"Scene": name, "Pooled IoU": c["pooled_iou"], "Mean IoU": c["mean_iou"], "Mean FN rate": c["mean_fn_rate"],
                    "Mean FP share": c["mean_fp_share"], "Pooled IoU before shift fix": v["uncorrected"]["pooled_iou"]}
        acc = pd.DataFrame([acc_row(sid, v) for sid, v in ps["per_scene"].items()] + [acc_row("All tiles", ps["overall"])])
        split_of = table.drop_duplicates("scene_id").set_index("scene_id").split.to_dict() if table is not None else {}
        acc.insert(1, "Split", acc.Scene.map(split_of).fillna("all"))
        st.dataframe(acc, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in acc.columns[2:]})
        st.caption(ps.get("note", ""))

    corr = results["feature_correlations"]
    if corr is not None:
        st.subheader("Feature correlations (predictions only, all tiles)")
        cm = corr.rename(columns={corr.columns[0]: "a"}).melt(id_vars="a", var_name="b", value_name="rho")
        feats = list(corr.columns[1:])
        heat = alt.Chart(cm).mark_rect().encode(
            x=alt.X("b:N", sort=feats, title=None), y=alt.Y("a:N", sort=feats, title=None),
            color=alt.Color("rho:Q", scale=alt.Scale(scheme="blueorange", domain=[-1, 1]), title="Spearman ρ"),
            tooltip=["a", "b", alt.Tooltip("rho:Q", format=".2f")]).properties(height=420)
        st.altair_chart(heat, width="stretch", height=560)
        st.caption("Mask-based features overlap strongly with coverage, so the combined score mostly tracks coverage.")

    fe, fs = results["fitted_evaluation_results"], results["fitted_spearman"]
    if fe is not None:
        st.subheader("Separate analysis: fitted variants")
        st.warning("These models were **fitted to labelled error on the validation split** and evaluated once on test. "
                   "They are a different kind of method from the hand-set v1 heuristic above and do not replace it.")
        t = fe.pivot_table(index="model", columns="budget", values="ecr")
        t.loc["random"] = fe.drop_duplicates("budget").set_index("budget").random_ecr.reindex(t.columns).values
        t.columns = [f"ECR @ {round(100 * c)}%" for c in t.columns]
        if fs is not None:
            t = t.join(fs.set_index("model")[["spearman_rho"]].rename(columns={"spearman_rho": "Spearman ρ"}))
        t = t.reindex([m for m in ["random", *FITTED_LABELS] if m in t.index]).astype(float)
        t.index = [FITTED_LABELS.get(m, STRATEGY_LABELS["random"]) for m in t.index]
        st.dataframe(t.style.format("{:.3f}", na_rep="n/a"), width="stretch")
        st.caption("Test split, primary error (1 − IoU). Details: results/FINDINGS.md section 7.")

    st.subheader("Representative examples")
    if not evaluation_mode:
        st.caption("These examples overlay ground truth. Turn on **Evaluation mode** in the sidebar to see them.")
    else:
        st.caption("Green = true positive, orange = false positive, red = false negative. Selection rule fixed before "
                   "looking (scripts/analyze_results.py).")
        ex = [("highest_risk.png", "Highest review priority"), ("lowest_risk.png", "Lowest review priority"),
              ("wrong_high_risk_low_error.png", "MapGap wrong: high priority, low error"),
              ("wrong_low_risk_high_error.png", "MapGap wrong: low priority, high error")]
        for i in range(0, len(ex), 2):
            for col, (name, cap) in zip(st.columns(2), ex[i:i + 2]):
                with col:
                    show_image(EXAMPLES / name, cap)
        lesson = markdown_section(FINDINGS, "Examples")
        if lesson and "**Lesson:**" in lesson:
            st.markdown(lesson[lesson.index("**Lesson:**"):])

    st.subheader("Failures and limitations")
    lim = markdown_section(FINDINGS, "Limitations")
    if lim is None:
        st.info("No limitations section found in results/FINDINGS.md yet.")
    else:
        st.markdown(lim)
        st.caption("Section numbers refer to results/FINDINGS.md.")
    with st.expander("Saved figures (300 dpi, from scripts/run_evaluation.py)"):
        figs = sorted(FIGURES.glob("*.png")) if FIGURES.is_dir() else []
        if not figs:
            st.caption("No figures saved yet.")
        for fig in figs:
            st.image(str(fig), caption=fig.name, width="stretch")


def page_about() -> None:
    st.title("About the Research")
    st.warning("MapGap AI is an experimental research prototype from a student project. It is **not** a production "
               "humanitarian mapping system and must not be used to make decisions about people.")
    st.subheader("The problem")
    st.write("AI models now map millions of buildings from aerial and satellite images, but they make mistakes: missed "
             "buildings, merged roofs, false detections. Human reviewers cannot check everything, so they need to know "
             "where to look first.")
    st.subheader("Research question")
    st.write("Can characteristics of AI-generated building predictions identify image tiles with higher mapping error, "
             "and prioritise human review better than random review and single-feature baselines?")
    st.subheader("How MapGap works")
    if scoring is not None:
        w = scoring["weights"]
        st.markdown("Each tile gets a 0–100 **review priority**: a weighted sum of three features measured from the "
                    "AI predictions only, each scaled between its validation 5th and 95th percentile.\n\n" +
                    "\n".join(f"- **{COMPONENTS[k]['label']}** (weight {v:.2f}): {COMPONENTS[k]['measures']}."
                              for k, v in w.items()) +
                    "\n\nThe weights were set by hand, not fitted to error data, and frozen before testing.")
    else:
        empty_state("Scoring configuration", "python scripts/run_analysis.py")
    st.caption(f"Colour bands in the app: higher ≥ {BANDS['high']}, medium ≥ {BANDS['medium']}. They are a display "
               "convention, not a statistical threshold.")

    st.subheader("Dataset")
    counts = table.groupby("scene_id").agg(tiles=("tile_id", "size"), split=("split", "first")) if table is not None else None
    rows = []
    for sc in config.scenes:
        sid = sc["scene_id"]
        known = counts is not None and sid in counts.index
        rows.append({"Scene": f"{sc['region']} {sid}", "Image date": sc.get("image_date", ""),
                     "Tiles": int(counts.loc[sid, "tiles"]) if known else 0,
                     "Split": counts.loc[sid, "split"] if known else "",
                     "Imagery licence": sc.get("image_licence", ""), "Label licence": sc.get("label_licence", "")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Open Cities AI Challenge (Tier 1) drone imagery and manual labels. Tiles are "
               f"{config.tile_size_m:.0f} m × {config.tile_size_m:.0f} m at {config.resolution_m} m per pixel. "
               "The split is by scene, so no neighbouring tiles sit on both sides.")

    st.subheader("Model")
    st.write("Predictions come from **Google Open Buildings v3**, an existing model run by Google on satellite imagery. "
             "MapGap does not train a detector. The source provides building outlines with a confidence per building, "
             "but no per-pixel probability maps, so uncertainty features are not used.")
    shifts = config.data_dir / "predictions" / "scene_shifts.csv"
    if shifts.is_file():
        sh = pd.read_csv(shifts)
        st.caption("Outlines were aligned with one shift per scene, estimated on separate cells: " +
                   "; ".join(f"{r.region} {r.scene_id}: dx {r.dx_m:+.2f} m, dy {r.dy_m:+.2f} m" for r in sh.itertuples()) + ".")

    st.subheader("Limitations")
    lim = markdown_section(FINDINGS, "Limitations")
    st.markdown(lim if lim else "See `results/FINDINGS.md` once the evaluation has been written up.")
    if lim:
        st.caption("Copied live from results/FINDINGS.md; section numbers refer to that file.")

    st.subheader("Ethical considerations")
    st.markdown("- MapGap only suggests **where a human should look**. It never edits maps or submits changes.\n"
                "- Scores describe image tiles, not people or households, and support no population or aid claims.\n"
                "- Labels and predictions reflect when and how images were taken; a building missing from the labels "
                "is not missing in reality.\n"
                "- Data licences are respected; imagery and labels are not stored in the repository.")

    st.subheader("References and links")
    links = [(sc["region"] + " " + sc["scene_id"], sc["stac_item_url"]) for sc in config.scenes if sc.get("stac_item_url")]
    st.markdown("- Open Cities AI Challenge dataset (GFDRR), Radiant MLHub mirror: "
                "https://radiant-mlhub.s3.us-west-2.amazonaws.com/open-cities-ai-challenge/\n"
                "- Google Open Buildings: https://sites.research.google/gr/open-buildings/\n" +
                "\n".join(f"- Scene metadata {name}: {url}" for name, url in links))
    github = APP.get("github_url") or ""
    st.markdown(f"**Code:** {github}" if github else "**Code:** GitHub repository not published yet.")
    st.caption("Full reference list: research report (in progress, `research/paper.md`).")


{"Overview": page_overview, "Map Explorer": page_map_explorer, "Risk Analysis": page_risk_analysis,
 "Review Queue": page_review_queue, "Evaluation": page_evaluation, "About the Research": page_about}[page]()
