"""Central configuration for MapGap.

All paths, weights, seeds and thresholds come from ``config.yaml`` at the repo root, so no
module hardcodes a local path. Set ``MAPGAP_DATA_DIR`` to keep data somewhere else
(``MAPGAP_RESULTS_DIR`` does the same for results, e.g. to test the app's empty states).

How to test: ``python -c "from mapgap.config import load_config; print(load_config())"``
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


@dataclass(frozen=True)
class MapGapConfig:
    """Typed view of ``config.yaml``."""

    data_dir: Path
    results_dir: Path
    tile_size_m: float
    resolution_m: float
    n_tiles_per_scene: int
    edge_buffer_m: float
    min_valid_fraction: float
    scenes: tuple[dict[str, str], ...]
    predictions: dict[str, Any]
    split: dict[str, Any]
    connectivity: int
    large_region_factor: float
    min_region_px: int
    weights: dict[str, float]
    normalization_percentiles: tuple[float, float]
    primary_metric: str
    review_budgets: tuple[float, ...]
    random_repeats: int
    seed: int
    evaluation: dict[str, Any]
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def tile_px(self) -> int:
        """Tile edge length in pixels (size_m / resolution_m), checked to be a whole number."""
        px = self.tile_size_m / self.resolution_m
        if abs(px - round(px)) > 1e-6:
            raise ValueError(f"tiles.size_m / tiles.resolution_m must be a whole number, got {px}")
        return int(round(px))

    @property
    def metrics_dir(self) -> Path:
        return self.results_dir / "metrics"


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> MapGapConfig:
    """Read the YAML config and return a validated :class:`MapGapConfig`.

    Raises:
        FileNotFoundError: if the config file does not exist.
        ValueError: if the risk weights are negative or do not sum to 1.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}

    def resolve(p: str) -> Path:
        candidate = Path(p)
        return candidate if candidate.is_absolute() else REPO_ROOT / candidate

    data_dir = Path(os.environ["MAPGAP_DATA_DIR"]) if "MAPGAP_DATA_DIR" in os.environ else resolve(raw["paths"]["data_dir"])
    weights = {k: float(v) for k, v in raw["risk_scoring"]["weights"].items()}
    if any(w < 0 for w in weights.values()) or abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError(f"Risk weights must be non-negative and sum to 1, got {weights}")

    return MapGapConfig(
        data_dir=data_dir,
        results_dir=Path(os.environ["MAPGAP_RESULTS_DIR"]) if "MAPGAP_RESULTS_DIR" in os.environ
        else resolve(raw["paths"]["results_dir"]),
        tile_size_m=float(raw["tiles"]["size_m"]),
        resolution_m=float(raw["tiles"]["resolution_m"]),
        n_tiles_per_scene=int(raw["tiles"]["n_tiles_per_scene"]),
        edge_buffer_m=float(raw["tiles"]["edge_buffer_m"]),
        min_valid_fraction=float(raw["tiles"]["min_valid_fraction"]),
        scenes=tuple(dict(s) for s in raw.get("scenes", [])),
        predictions=dict(raw.get("predictions", {})),
        split=dict(raw.get("split", {})),
        connectivity=int(raw["features"]["connectivity"]),
        large_region_factor=float(raw["features"]["large_region_factor"]),
        min_region_px=int(raw["features"]["min_region_px"]),
        weights=weights,
        normalization_percentiles=tuple(raw["risk_scoring"]["normalization_percentiles"]),
        primary_metric=str(raw["evaluation"]["primary_metric"]),
        review_budgets=tuple(float(b) for b in raw["evaluation"]["review_budgets"]),
        random_repeats=int(raw["evaluation"]["random_repeats"]),
        seed=int(raw["evaluation"]["seed"]),
        evaluation=dict(raw["evaluation"]),
        raw=raw,
    )
