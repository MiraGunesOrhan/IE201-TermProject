"""Task 4: Monte Carlo Estimation of Pi via the Strong Law of Large Numbers.

Samples random points (X_i, Y_i) uniformly in the unit square [0, 1]^2,
computes the running proportion inside the unit quarter-circle x^2 + y^2 <= 1,
and scales by 4 to estimate pi. Visualizes the geometric setup, convergence
trajectory toward pi, and the theoretical O(n^(-1/2)) error rate.
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from utils import PALETTE, configure_plot_style, get_rng, save_figure, save_json, style_axis

# For Bernoulli indicator I = 1(X^2 + Y^2 <= 1) with p = pi / 4,
# Var(4 * I) = 16 * p * (1 - p) = pi * (4 - pi).
PI_ESTIMATOR_SIGMA: float = math.sqrt(math.pi * (4.0 - math.pi))

DEFAULT_N: int = 100_000
SCATTER_POINTS: int = 2_500
PI_SEED: int = 202704
CHECKPOINTS: tuple[int, ...] = (10, 50, 100, 500, 1_000, 5_000, 10_000, 50_000, 100_000)


def simulate_monte_carlo_pi(n: int = DEFAULT_N, seed: int = PI_SEED) -> dict[str, Any]:
    """Estimate pi using Monte Carlo hit-or-miss integration on [0, 1]^2.

    Parameters
    ----------
    n : int, optional
        Total number of random points to sample. Defaults to ``100_000``.
    seed : int, optional
        Random seed for reproducibility. Defaults to ``PI_SEED``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing sampled coordinates, inside indicators, running
        pi estimates, absolute errors, and checkpoint diagnostics.
    """
    if n < 100:
        raise ValueError("Number of points n must be at least 100.")

    rng = get_rng(seed)
    x = rng.uniform(0.0, 1.0, size=n)
    y = rng.uniform(0.0, 1.0, size=n)

    inside = (x * x + y * y) <= 1.0
    n_grid = np.arange(1, n + 1, dtype=np.int64)
    pi_hat = 4.0 * np.cumsum(inside, dtype=np.float64) / n_grid
    abs_error = np.abs(pi_hat - math.pi)

    checkpoint_rows: list[dict[str, float | int]] = []
    for k in CHECKPOINTS:
        if k <= n:
            err = float(abs_error[k - 1])
            checkpoint_rows.append(
                {
                    "n": int(k),
                    "pi_hat": float(pi_hat[k - 1]),
                    "abs_error": err,
                    "rel_error_pct": float(100.0 * err / math.pi),
                    "theoretical_se": float(PI_ESTIMATOR_SIGMA / math.sqrt(k)),
                }
            )

    return {
        "n": n,
        "seed": seed,
        "x": x,
        "y": y,
        "inside": inside,
        "n_grid": n_grid,
        "pi_hat": pi_hat,
        "abs_error": abs_error,
        "final_pi_hat": float(pi_hat[-1]),
        "final_abs_error": float(abs_error[-1]),
        "final_rel_error_pct": float(100.0 * abs_error[-1] / math.pi),
        "inside_count": int(np.sum(inside)),
        "checkpoints": checkpoint_rows,
    }


def plot_monte_carlo_pi(result: dict[str, Any], filename: str = "pi_estimation.png") -> str:
    """Create a 3-panel visualization of Monte Carlo pi estimation.

    Panels display: (a) geometric dartboard sampling in [0, 1]^2,
    (b) running estimate pi_hat_n vs. n, and (c) log-log error analysis
    against the theoretical standard error sqrt(pi * (4 - pi) / n).

    Parameters
    ----------
    result : dict[str, Any]
        Output dictionary from :func:`simulate_monte_carlo_pi`.
    filename : str, optional
        Output filename inside ``results/figures/``. Defaults to ``"pi_estimation.png"``.

    Returns
    -------
    str
        Path to the saved PNG figure as a string.
    """
    configure_plot_style()
    n = result["n"]
    n_grid = result["n_grid"]
    pi_hat = result["pi_hat"]
    abs_error = result["abs_error"]

    fig, (ax_geo, ax_conv, ax_err) = plt.subplots(1, 3, figsize=(15.4, 4.8))

    # --- Panel (a): Geometric visualization of first SCATTER_POINTS draws ---
    k_vis = min(SCATTER_POINTS, n)
    x_vis = result["x"][:k_vis]
    y_vis = result["y"][:k_vis]
    in_vis = result["inside"][:k_vis]

    ax_geo.scatter(
        x_vis[in_vis],
        y_vis[in_vis],
        s=7,
        color=PALETTE["teal"],
        alpha=0.55,
        edgecolors="none",
        label=f"Inside ({int(in_vis.sum()):,})",
    )
    ax_geo.scatter(
        x_vis[~in_vis],
        y_vis[~in_vis],
        s=7,
        color=PALETTE["crimson"],
        alpha=0.45,
        edgecolors="none",
        label=f"Outside ({int((~in_vis).sum()):,})",
    )
    theta = np.linspace(0.0, math.pi / 2.0, 250)
    ax_geo.plot(
        np.cos(theta),
        np.sin(theta),
        color=PALETTE["navy"],
        linewidth=2.0,
        label=r"$x^2 + y^2 = 1$",
    )
    ax_geo.set_xlim(0.0, 1.0)
    ax_geo.set_ylim(0.0, 1.0)
    ax_geo.set_aspect("equal", adjustable="box")
    ax_geo.set_xlabel(r"$x \sim U[0, 1]$")
    ax_geo.set_ylabel(r"$y \sim U[0, 1]$")
    ax_geo.set_title(f"(a) Unit Quarter-Circle (first {k_vis:,} pts)")
    style_axis(ax_geo)
    ax_geo.legend(loc="lower left", fontsize=8.3, markerscale=1.8)

    # --- Panel (b): Running estimate pi_hat vs. n ---
    mask = n_grid >= 10
    n_sub = n_grid[mask]
    se_sub = PI_ESTIMATOR_SIGMA / np.sqrt(n_sub)

    ax_conv.fill_between(
        n_sub,
        math.pi - 1.96 * se_sub,
        math.pi + 1.96 * se_sub,
        color=PALETTE["light_blue"],
        alpha=0.45,
        label=r"$\pi \pm 1.96\,\mathrm{SE}(n)$",
    )
    ax_conv.plot(
        n_sub,
        pi_hat[mask],
        color=PALETTE["navy"],
        linewidth=1.35,
        label=r"Estimate $\hat{\pi}_n$",
    )
    ax_conv.axhline(
        math.pi,
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=1.3,
        label=rf"True $\pi \approx {math.pi:.5f}$",
    )
    ax_conv.set_xscale("log")
    ax_conv.set_xlim(10, n)
    ax_conv.set_ylim(2.6, 3.7)
    ax_conv.set_xlabel(r"Number of points $n$ (log scale)")
    ax_conv.set_ylabel(r"Estimated $\hat{\pi}_n$")
    ax_conv.set_title(r"(b) Convergence of $\hat{\pi}_n$ to $\pi$")
    style_axis(ax_conv)
    ax_conv.legend(loc="upper right", fontsize=8.3)

    summary_text = (
        f"$n = {n:,}$\n"
        f"$\\hat{{\\pi}} = {result['final_pi_hat']:.5f}$\n"
        f"$|\\mathrm{{Error}}| = {result['final_abs_error']:.5f}$ ({result['final_rel_error_pct']:.3f}%)"
    )
    ax_conv.text(
        0.04,
        0.06,
        summary_text,
        transform=ax_conv.transAxes,
        fontsize=8.3,
        va="bottom",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#BDC3C7", "alpha": 0.92},
    )

    # --- Panel (c): Log-log error analysis ---
    err_sub = np.maximum(abs_error[mask], 1e-7)
    ax_err.plot(
        n_sub,
        err_sub,
        color=PALETTE["navy"],
        linewidth=0.85,
        alpha=0.75,
        label=r"Empirical $|\hat{\pi}_n - \pi|$",
    )
    ax_err.plot(
        n_sub,
        se_sub,
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=1.6,
        label=r"Theoretical $\mathrm{SE} = \sqrt{\pi(4-\pi)/n}$",
    )
    ax_err.set_xscale("log")
    ax_err.set_yscale("log")
    ax_err.set_xlim(10, n)
    ax_err.set_ylim(1e-5, 2.0)
    ax_err.set_xlabel(r"Number of points $n$ (log scale)")
    ax_err.set_ylabel(r"Absolute error $|\hat{\pi}_n - \pi|$ (log scale)")
    ax_err.set_title(r"(c) Monte Carlo Error Rate $O(n^{-1/2})$")
    style_axis(ax_err)
    ax_err.legend(loc="lower left", fontsize=8.3)

    fig.suptitle(
        r"Monte Carlo Estimation of $\pi$ as a Geometric Application of the SLLN",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    saved_path = save_figure(fig, filename)
    return str(saved_path)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for standalone script execution."""
    parser = argparse.ArgumentParser(description="Monte Carlo estimation of pi.")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help=f"Number of random points (default: {DEFAULT_N}).")
    parser.add_argument("--seed", type=int, default=PI_SEED, help=f"Random seed (default: {PI_SEED}).")
    return parser.parse_args()


def main() -> None:
    """Execute Task 4 Monte Carlo pi estimation, save figure and JSON summary, and print results."""
    args = parse_args()
    result = simulate_monte_carlo_pi(n=args.n, seed=args.seed)
    fig_path = plot_monte_carlo_pi(result)

    json_payload = {
        "task": "Task 4 - Monte Carlo Pi Estimation",
        "true_pi": math.pi,
        "theoretical_single_sample_std": PI_ESTIMATOR_SIGMA,
        "n": result["n"],
        "seed": result["seed"],
        "inside_count": result["inside_count"],
        "final_pi_hat": result["final_pi_hat"],
        "final_abs_error": result["final_abs_error"],
        "final_rel_error_pct": result["final_rel_error_pct"],
        "checkpoints": result["checkpoints"],
    }
    json_path = save_json(json_payload, "pi_estimation_summary.json")

    print("=== Task 4: Monte Carlo Pi Estimation ===")
    print(f"n = {result['n']:,}, seed = {result['seed']}")
    print(
        f"Inside quarter-circle: {result['inside_count']:,} / {result['n']:,} "
        f"| pi_hat = {result['final_pi_hat']:.6f} | |err| = {result['final_abs_error']:.6f} "
        f"({result['final_rel_error_pct']:.4f}%)"
    )
    print("Checkpoints:")
    for row in result["checkpoints"]:
        print(
            f"  n = {row['n']:>7,d} | pi_hat = {row['pi_hat']:.6f} "
            f"| |err| = {row['abs_error']:.6f} ({row['rel_error_pct']:.3f}%) "
            f"| SE = {row['theoretical_se']:.6f}"
        )
    print(f"Saved figure : {fig_path}")
    print(f"Saved summary: {json_path}")


if __name__ == "__main__":
    main()
