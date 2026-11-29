"""MapGap AI Streamlit app (minimal shell).

Run: ``streamlit run app/main.py``

The app only DISPLAYS saved results from ``results/``. It never computes or hardcodes
experimental numbers: if evaluation has not been run, it shows an empty state.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from mapgap.config import load_config

PAGES = ["Overview", "Map Explorer", "Risk Analysis", "Review Queue", "Evaluation", "About the Research"]

st.set_page_config(page_title="MapGap AI", page_icon="🗺️", layout="wide")
config = load_config()
evaluation_file = config.metrics_dir / "evaluation_summary.json"


def load_evaluation_summary(path: Path) -> dict | None:
    """Return the saved evaluation summary, or None if the experiment has not been run."""
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def empty_state(what: str) -> None:
    st.info(f"**{what} not available yet.** The evaluation has not been run, so there are no results to show. "
            "Run `python scripts/run_evaluation.py` (coming in Week 2) and reload this page.")


with st.sidebar:
    st.title("MAPGAP AI")
    st.caption("Finding the buildings that AI misses.")
    page = st.radio("Page", PAGES, label_visibility="collapsed")
    evaluation_mode = st.toggle("Evaluation mode (show ground truth)", value=False)
    st.divider()
    st.caption("Experimental research prototype. Not a production humanitarian mapping system. "
               "Risk scores are review priorities, not verified errors.")

summary = load_evaluation_summary(evaluation_file)

if page == "Overview":
    st.title("MAPGAP AI")
    st.subheader("Finding the buildings that AI misses.")
    st.write("MapGap AI analyzes automated building-footprint predictions and prioritizes areas that may "
             "benefit from human verification.")
    if summary is None:
        empty_state("Project statistics")
    else:
        cols = st.columns(4)
        for col, (label, key) in zip(cols, [("Image tiles", "n_tiles"), ("Evaluated tiles", "n_evaluated"),
                                            ("Mean IoU", "mean_iou"), ("Error Capture Rate@20%", "ecr_20")]):
            col.metric(label, summary.get(key, "n/a"))
    st.markdown("**How it works:** aerial tile → AI building predictions → geometric features "
                "(coverage, connected regions, shape) → 0–100 review-priority score → ranked review queue → "
                "checked against ground truth.")
elif page == "About the Research":
    st.title("About the Research")
    st.markdown("Research question: can characteristics of AI-generated building predictions identify tiles with "
                "higher mapping-error rates, and prioritize human review better than random review?")
    st.markdown("Data: Open Cities AI Challenge labels (ODbL) and imagery (CC BY 4.0); predictions from "
                "Google Open Buildings v3. Full limitations, ethics and references will be added here.")
else:
    st.title(page)
    st.warning("This page is a placeholder. It will be built in Week 3 (SPEC.md section 10).")
    if page in ("Evaluation", "Review Queue") and summary is None:
        empty_state("Evaluation results")
    if evaluation_mode and page == "Map Explorer":
        st.caption("Evaluation mode is on: ground-truth overlays will appear here once tiles are prepared.")
