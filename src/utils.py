"""Shared utilities for IE 201 Probability Term Project simulations.

Centralizes project directory resolution, deterministic random number
generation, consistent publication-quality Matplotlib styling, and file I/O
helpers for saving figures and reproducible numerical summaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

# Use non-interactive backend so scripts run reliably in headless / CI shells.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Default seed chosen for full reproducibility across all project simulations.
DEFAULT_SEED: int = 202701

# Resolve paths relative to this module so scripts work from any working directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
DISTRIBUTIONS_FIGURES_DIR: Path = FIGURES_DIR / "distributions"
DATA_DIR: Path = RESULTS_DIR / "data"

# Colorblind-friendly palette with strong contrast on white backgrounds.
PALETTE: dict[str, str] = {
    "navy": "#1B4F72",
    "crimson": "#B03A2E",
    "teal": "#117864",
    "amber": "#B9770E",
    "slate": "#5D6D7E",
    "light_blue": "#AED6F1",
    "light_coral": "#F5B7B1",
    "grid": "#D5D8DC",
}


def get_rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Return a reproducible NumPy PCG64 random number generator.

    Using ``np.random.default_rng`` instead of the legacy global ``np.random.seed``
    isolates each experiment's random stream and provides superior statistical
    properties (PCG64 bit generator).

    Parameters
    ----------
    seed : int, optional
        Integer seed for initializing the generator. Defaults to ``DEFAULT_SEED``.

    Returns
    -------
    np.random.Generator
        Initialized random generator instance.
    """
    return np.random.default_rng(seed)


def configure_plot_style() -> None:
    """Apply consistent, publication-ready Matplotlib rcParams across figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#34495E",
            "axes.linewidth": 0.9,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D5D8DC",
            "legend.framealpha": 0.92,
            "font.family": "DejaVu Sans",
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.75,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Clean up subplot spines and apply a subtle background grid.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes object to style.
    grid_axis : {"both", "x", "y"}, optional
        Axis along which to draw dashed gridlines. Defaults to ``"both"``.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, which="major")
    ax.set_axisbelow(True)


def save_figure(
    fig: plt.Figure,
    filename: str,
    subdir: str | None = None,
    dpi: int = 300,
) -> Path:
    """Save a Matplotlib figure into ``results/figures`` and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    filename : str
        Output filename (e.g., ``"slln_uniform.png"``).
    subdir : str or None, optional
        Optional subdirectory under ``results/figures`` (e.g., ``"distributions"``).
    dpi : int, optional
        Output resolution in dots per inch. Defaults to ``300``.

    Returns
    -------
    pathlib.Path
        Absolute path to the saved figure file.
    """
    target_dir = FIGURES_DIR / subdir if subdir else FIGURES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / filename
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def save_json(payload: dict[str, Any], filename: str) -> Path:
    """Write a JSON summary file into ``results/data`` with deterministic formatting.

    Parameters
    ----------
    payload : dict[str, Any]
        Serializable dictionary of simulation parameters and summary metrics.
    filename : str
        Output filename (e.g., ``"slln_uniform_summary.json"``).

    Returns
    -------
    pathlib.Path
        Absolute path to the saved JSON file.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_DIR / filename
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")
    return output_path
