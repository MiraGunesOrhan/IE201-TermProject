"""Task 2: Experimental Verification of the Strong Law of Large Numbers (SLLN).

Generates an i.i.d. sequence from the standard uniform distribution U[0, 1]
(mean mu = 0.5, variance sigma^2 = 1/12), computes the cumulative sample mean
S_n / n along a single long sample path, and visualizes both almost-sure
convergence toward mu = 0.5 and the empirical O(n^(-1/2)) error decay rate.
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from utils import PALETTE, configure_plot_style, get_rng, save_figure, save_json, style_axis

# Analytical moments of Uniform(0, 1)
UNIFORM_MEAN: float = 0.5
UNIFORM_VARIANCE: float = 1.0 / 12.0
UNIFORM_STD: float = math.sqrt(UNIFORM_VARIANCE)

# Default simulation parameters (guide recommends n >= 10,000)
DEFAULT_N: int = 50_000
SLLN_SEED: int = 202702
CHECKPOINTS: tuple[int, ...] = (10, 50, 100, 500, 1_000, 5_000, 10_000, 25_000, 50_000)
TOLERANCES: tuple[float, ...] = (0.05, 0.01, 0.005, 0.002)


def simulate_slln_uniform(n: int = DEFAULT_N, seed: int = SLLN_SEED) -> dict[str, Any]:
    """Run a single long SLLN trajectory for X_i ~ U[0, 1].

    Parameters
    ----------
    n : int, optional
        Total number of i.i.d. Uniform(0, 1) observations to draw.
        Defaults to ``50_000``.
    seed : int, optional
        Random seed for reproducibility. Defaults to ``SLLN_SEED``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing sample indices ``n_grid``, cumulative means
        ``cum_mean``, absolute errors ``abs_error``, checkpoint metrics, and
        last-exit indices for reference tolerances.
    """
    if n < 10:
        raise ValueError("Sample size n must be at least 10.")

    rng = get_rng(seed)
    samples = rng.uniform(0.0, 1.0, size=n)

    n_grid = np.arange(1, n + 1, dtype=np.int64)
    cum_mean = np.cumsum(samples) / n_grid
    abs_error = np.abs(cum_mean - UNIFORM_MEAN)

    # Record trajectory snapshots at key sample sizes for tabular reporting.
    checkpoint_rows: list[dict[str, float | int]] = []
    for k in CHECKPOINTS:
        if k <= n:
            checkpoint_rows.append(
                {
                    "n": int(k),
                    "cumulative_mean": float(cum_mean[k - 1]),
                    "abs_error": float(abs_error[k - 1]),
                    "theoretical_se": float(UNIFORM_STD / math.sqrt(k)),
                }
            )

    # Last-exit index N(eps) = max{k <= n : |Xbar_k - mu| > eps}.
    # Finite last-exit times empirically reflect almost-sure convergence.
    last_exit: dict[str, int] = {}
    for eps in TOLERANCES:
        exceedances = np.flatnonzero(abs_error > eps)
        last_exit[f"eps_{eps}"] = int(exceedances[-1] + 1) if exceedances.size > 0 else 0

    return {
        "n": n,
        "seed": seed,
        "n_grid": n_grid,
        "cum_mean": cum_mean,
        "abs_error": abs_error,
        "final_mean": float(cum_mean[-1]),
        "final_abs_error": float(abs_error[-1]),
        "checkpoints": checkpoint_rows,
        "last_exit_index": last_exit,
    }


def plot_slln_uniform(result: dict[str, Any], filename: str = "slln_uniform.png") -> str:
    """Plot cumulative sample mean and error decay for U[0, 1] SLLN.

    Parameters
    ----------
    result : dict[str, Any]
        Output dictionary from :func:`simulate_slln_uniform`.
    filename : str, optional
        Target filename inside ``results/figures/``. Defaults to ``"slln_uniform.png"``.

    Returns
    -------
    str
        Path to the saved PNG figure as a string.
    """
    configure_plot_style()
    n = result["n"]
    n_grid = result["n_grid"]
    cum_mean = result["cum_mean"]
    abs_error = result["abs_error"]

    # Pointwise 95% normal-approximation envelope around mu = 0.5 for visual scale.
    se_curve = UNIFORM_STD / np.sqrt(n_grid)
    upper_band = np.clip(UNIFORM_MEAN + 1.96 * se_curve, 0.0, 1.0)
    lower_band = np.clip(UNIFORM_MEAN - 1.96 * se_curve, 0.0, 1.0)

    fig, (ax_path, ax_err) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # --- Panel (a): Cumulative mean trajectory (log-x reveals both small & large n) ---
    ax_path.fill_between(
        n_grid,
        lower_band,
        upper_band,
        color=PALETTE["light_blue"],
        alpha=0.45,
        label=r"$\mu \pm 1.96\,\sigma / \sqrt{n}$ envelope",
    )
    ax_path.plot(
        n_grid,
        cum_mean,
        color=PALETTE["navy"],
        linewidth=1.35,
        label=r"Cumulative mean $\bar{X}_n = S_n / n$",
    )
    ax_path.axhline(
        UNIFORM_MEAN,
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=1.3,
        label=r"Theoretical mean $\mu = 0.5$",
    )
    ax_path.set_xscale("log")
    ax_path.set_xlim(1, n)
    ax_path.set_ylim(0.15, 0.85)
    ax_path.set_xlabel(r"Number of observations $n$ (log scale)")
    ax_path.set_ylabel(r"Cumulative mean $\bar{X}_n$")
    ax_path.set_title("(a) Almost-Sure Convergence of Sample Path")
    style_axis(ax_path)
    ax_path.legend(loc="upper right")

    summary_text = (
        f"n = {n:,}\n"
        f"Final mean = {result['final_mean']:.5f}\n"
        f"|Error| = {result['final_abs_error']:.5f}"
    )
    ax_path.text(
        0.03,
        0.06,
        summary_text,
        transform=ax_path.transAxes,
        fontsize=8.8,
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#BDC3C7", "alpha": 0.92},
    )

    # --- Panel (b): Absolute error vs. n on log-log scale ---
    # Start at n = 10 to avoid log-scale distortion from single-sample noise.
    mask = n_grid >= 10
    n_sub = n_grid[mask]
    err_sub = np.maximum(abs_error[mask], 1e-7)  # Guard against exact zero on log-y axis.

    ax_err.plot(
        n_sub,
        err_sub,
        color=PALETTE["navy"],
        linewidth=0.85,
        alpha=0.75,
        label=r"Empirical error $|\bar{X}_n - 0.5|$",
    )
    ax_err.plot(
        n_sub,
        UNIFORM_STD / np.sqrt(n_sub),
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=1.6,
        label=r"Theoretical $\sigma / \sqrt{n} \propto n^{-1/2}$",
    )
    ax_err.axhline(
        0.01,
        color=PALETTE["teal"],
        linestyle=":",
        linewidth=1.2,
        label=r"Tolerance $\varepsilon = 0.01$",
    )
    ax_err.set_xscale("log")
    ax_err.set_yscale("log")
    ax_err.set_xlim(10, n)
    ax_err.set_ylim(1e-5, 0.5)
    ax_err.set_xlabel(r"Number of observations $n$ (log scale)")
    ax_err.set_ylabel(r"Absolute error $|\bar{X}_n - \mu|$ (log scale)")
    ax_err.set_title(r"(b) Convergence Rate and $O(n^{-1/2})$ Scaling")
    style_axis(ax_err)
    ax_err.legend(loc="lower left")

    fig.suptitle(
        r"Strong Law of Large Numbers (SLLN) Simulation for i.i.d. $X_i \sim U[0, 1]$",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    saved_path = save_figure(fig, filename)
    return str(saved_path)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for standalone script execution."""
    parser = argparse.ArgumentParser(description="SLLN simulation for U[0, 1].")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="Number of observations (default: 50000).")
    parser.add_argument("--seed", type=int, default=SLLN_SEED, help=f"Random seed (default: {SLLN_SEED}).")
    return parser.parse_args()


def main() -> None:
    """Execute Task 2 SLLN simulation, save figure and JSON summary, and print results."""
    args = parse_args()
    result = simulate_slln_uniform(n=args.n, seed=args.seed)
    fig_path = plot_slln_uniform(result)

    json_payload = {
        "task": "Task 2 - SLLN Simulation (Uniform[0, 1])",
        "distribution": "Uniform(0, 1)",
        "theoretical_mean": UNIFORM_MEAN,
        "theoretical_variance": UNIFORM_VARIANCE,
        "n": result["n"],
        "seed": result["seed"],
        "final_mean": result["final_mean"],
        "final_abs_error": result["final_abs_error"],
        "checkpoints": result["checkpoints"],
        "last_exit_index": result["last_exit_index"],
    }
    json_path = save_json(json_payload, "slln_uniform_summary.json")

    print("=== Task 2: SLLN Simulation (Uniform[0, 1]) ===")
    print(f"n = {result['n']:,}, seed = {result['seed']}")
    print(f"Final cumulative mean: {result['final_mean']:.6f} (|error| = {result['final_abs_error']:.6f})")
    print("Checkpoints:")
    for row in result["checkpoints"]:
        print(
            f"  n = {row['n']:>6,d} | mean = {row['cumulative_mean']:.6f} "
            f"| |err| = {row['abs_error']:.6f} | SE = {row['theoretical_se']:.6f}"
        )
    print("Last-exit indices (after which |Xbar_n - 0.5| <= eps):")
    for key, idx in result["last_exit_index"].items():
        print(f"  {key}: n = {idx:,d}")
    print(f"Saved figure : {fig_path}")
    print(f"Saved summary: {json_path}")


if __name__ == "__main__":
    main()
