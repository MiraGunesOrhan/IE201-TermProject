"""Task 3: Experimental Verification of the Central Limit Theorem (CLT).

For several sample sizes n in {2, 5, 10, 30, 50}, generates m = 1,000
independent sums of i.i.d. U[0, 1] random variables, standardizes each sum
using the exact population moments (mu = 0.5, sigma = sqrt(1/12)), and
assesses convergence in distribution to N(0, 1) via histograms, Normal Q-Q
plots, and quantitative goodness-of-fit diagnostics.
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy import stats

from utils import PALETTE, configure_plot_style, get_rng, save_figure, save_json, style_axis

# Analytical moments of Uniform(0, 1)
UNIFORM_MEAN: float = 0.5
UNIFORM_VARIANCE: float = 1.0 / 12.0
UNIFORM_STD: float = math.sqrt(UNIFORM_VARIANCE)
UNIFORM_EXCESS_KURTOSIS: float = -1.2  # Exact excess kurtosis of U[0, 1] is -6/5

# Default simulation parameters matching the project guide
DEFAULT_N_VALUES: tuple[int, ...] = (2, 5, 10, 30, 50)
DEFAULT_M: int = 1_000
CLT_SEED: int = 202703


def simulate_clt_uniform(
    n_values: tuple[int, ...] = DEFAULT_N_VALUES,
    m: int = DEFAULT_M,
    seed: int = CLT_SEED,
) -> dict[str, Any]:
    """Generate standardized sums Z = (S_n - n*mu) / (sigma*sqrt(n)) for U[0, 1].

    Parameters
    ----------
    n_values : tuple[int, ...], optional
        Sample sizes n per sum. Defaults to ``(2, 5, 10, 30, 50)``.
    m : int, optional
        Number of independent replications per sample size. Defaults to ``1_000``.
    seed : int, optional
        Random seed for reproducibility. Defaults to ``CLT_SEED``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing standardized arrays keyed by ``n`` and summary
        statistics (moments, KS test against N(0, 1), Shapiro-Wilk test).
    """
    if m < 30:
        raise ValueError("Number of replications m must be at least 30.")

    rng = get_rng(seed)
    standardized: dict[int, np.ndarray] = {}
    metrics: list[dict[str, float | int]] = []

    for n in n_values:
        if n < 1:
            raise ValueError(f"Sample size n must be positive, got {n}.")
        # Draw (m, n) matrix of i.i.d. U[0, 1] variates and sum each row.
        samples = rng.uniform(0.0, 1.0, size=(m, n))
        sums = samples.sum(axis=1)
        z = (sums - n * UNIFORM_MEAN) / (UNIFORM_STD * math.sqrt(n))
        standardized[n] = z

        ks_stat, ks_p = stats.kstest(z, "norm")
        shapiro_w, shapiro_p = stats.shapiro(z)

        metrics.append(
            {
                "n": int(n),
                "m": int(m),
                "sample_mean": float(np.mean(z)),
                "sample_std": float(np.std(z, ddof=1)),
                "skewness": float(stats.skew(z)),
                "excess_kurtosis": float(stats.kurtosis(z, fisher=True)),
                "theoretical_excess_kurtosis": float(UNIFORM_EXCESS_KURTOSIS / n),
                "ks_stat": float(ks_stat),
                "ks_pvalue": float(ks_p),
                "shapiro_w": float(shapiro_w),
                "shapiro_pvalue": float(shapiro_p),
            }
        )

    return {
        "n_values": list(n_values),
        "m": m,
        "seed": seed,
        "standardized": standardized,
        "metrics": metrics,
    }


def plot_clt_histograms(result: dict[str, Any], filename: str = "clt_uniform_hist.png") -> str:
    """Plot standardized sum histograms with N(0, 1) density overlay for each n.

    The sixth subplot summarizes convergence quantitatively via the KS distance
    and absolute excess kurtosis across sample sizes.

    Parameters
    ----------
    result : dict[str, Any]
        Output dictionary from :func:`simulate_clt_uniform`.
    filename : str, optional
        Output filename inside ``results/figures/``. Defaults to ``"clt_uniform_hist.png"``.

    Returns
    -------
    str
        Path to the saved PNG figure as a string.
    """
    configure_plot_style()
    metrics = result["metrics"]
    standardized = result["standardized"]
    m = result["m"]

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.0))
    axes_flat = axes.ravel()
    x_grid = np.linspace(-4.0, 4.0, 400)
    normal_pdf = stats.norm.pdf(x_grid)

    for idx, row in enumerate(metrics):
        ax = axes_flat[idx]
        n = row["n"]
        z = standardized[n]

        ax.hist(
            z,
            bins=28,
            range=(-4.0, 4.0),
            density=True,
            color=PALETTE["navy"],
            alpha=0.72,
            edgecolor="white",
            linewidth=0.6,
            label=r"Empirical $Z$",
        )
        ax.plot(
            x_grid,
            normal_pdf,
            color=PALETTE["crimson"],
            linewidth=2.0,
            label=r"$N(0, 1)$ density",
        )
        ax.set_xlim(-4.0, 4.0)
        ax.set_ylim(0.0, 0.52)
        ax.set_xlabel(r"Standardized sum $Z$")
        ax.set_ylabel("Density")
        ax.set_title(f"n = {n}  (m = {m:,})")
        style_axis(ax)

        stats_box = (
            f"Mean = {row['sample_mean']:+.3f}\n"
            f"SD = {row['sample_std']:.3f}\n"
            f"Kurt = {row['excess_kurtosis']:+.3f}\n"
            f"KS D = {row['ks_stat']:.3f}"
        )
        ax.text(
            0.97,
            0.95,
            stats_box,
            transform=ax.transAxes,
            fontsize=8.2,
            ha="right",
            va="top",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#BDC3C7", "alpha": 0.92},
        )
        if idx == 0:
            ax.legend(loc="upper left", fontsize=8.3)

    # Sixth panel: quantitative convergence diagnostics vs. n
    ax_diag = axes_flat[5]
    n_arr = np.array([r["n"] for r in metrics], dtype=float)
    ks_arr = np.array([r["ks_stat"] for r in metrics], dtype=float)
    abs_kurt = np.array([abs(r["excess_kurtosis"]) for r in metrics], dtype=float)
    theo_kurt = np.abs(UNIFORM_EXCESS_KURTOSIS / n_arr)

    ax_diag.plot(
        n_arr,
        abs_kurt,
        marker="o",
        color=PALETTE["navy"],
        linewidth=1.8,
        label=r"Empirical $|\mathrm{Excess\ Kurtosis}|$",
    )
    ax_diag.plot(
        n_arr,
        theo_kurt,
        linestyle="--",
        color=PALETTE["slate"],
        linewidth=1.3,
        label=r"Theoretical $1.2 / n$",
    )
    ax_diag.plot(
        n_arr,
        ks_arr,
        marker="s",
        color=PALETTE["teal"],
        linewidth=1.8,
        label=r"KS distance $D_n$ vs. $N(0,1)$",
    )
    ax_diag.set_xscale("log")
    ax_diag.xaxis.set_major_locator(mticker.FixedLocator(n_arr))
    ax_diag.xaxis.set_major_formatter(mticker.FixedFormatter([str(int(v)) for v in n_arr]))
    ax_diag.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_diag.set_xlabel(r"Sample size $n$ (log scale)")
    ax_diag.set_ylabel("Departure from Normality")
    ax_diag.set_title("Convergence Diagnostics vs. n")
    style_axis(ax_diag)
    ax_diag.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(
        r"Central Limit Theorem (CLT) Simulation for $U[0, 1]$: Standardized Sum Histograms",
        fontsize=13.2,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    saved_path = save_figure(fig, filename)
    return str(saved_path)


def plot_clt_qq(result: dict[str, Any], filename: str = "clt_uniform_qq.png") -> str:
    """Plot Normal Q-Q diagnostics against exact N(0, 1) quantiles for each n.

    Uses the 45-degree reference line y = x (rather than a best-fit linear
    regression) so deviations in location, scale, or tail weight relative to
    the standard normal N(0, 1) are immediately visible.

    Parameters
    ----------
    result : dict[str, Any]
        Output dictionary from :func:`simulate_clt_uniform`.
    filename : str, optional
        Output filename inside ``results/figures/``. Defaults to ``"clt_uniform_qq.png"``.

    Returns
    -------
    str
        Path to the saved PNG figure as a string.
    """
    configure_plot_style()
    metrics = result["metrics"]
    standardized = result["standardized"]
    m = result["m"]

    # Hazen plotting positions p_i = (i - 0.5) / m avoid +/-inf endpoints in norm.ppf.
    probs = (np.arange(1, m + 1) - 0.5) / m
    theo_quantiles = stats.norm.ppf(probs)
    lim = 3.6

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.0))
    axes_flat = axes.ravel()

    for idx, row in enumerate(metrics):
        ax = axes_flat[idx]
        n = row["n"]
        z_sorted = np.sort(standardized[n])

        ax.scatter(
            theo_quantiles,
            z_sorted,
            s=11,
            color=PALETTE["navy"],
            alpha=0.62,
            edgecolors="none",
            label="Sample quantiles",
        )
        ax.plot(
            [-lim, lim],
            [-lim, lim],
            color=PALETTE["crimson"],
            linestyle="--",
            linewidth=1.5,
            label=r"45° line ($y = x$)",
        )
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"Theoretical $N(0, 1)$ Quantiles")
        ax.set_ylabel(r"Sample Quantiles of $Z$")
        ax.set_title(f"Normal Q-Q Plot: n = {n}")
        style_axis(ax)

        ax.text(
            0.04,
            0.94,
            f"Shapiro p = {row['shapiro_pvalue']:.3f}\nKS p = {row['ks_pvalue']:.3f}",
            transform=ax.transAxes,
            fontsize=8.3,
            va="top",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#BDC3C7", "alpha": 0.92},
        )
        if idx == 0:
            ax.legend(loc="lower right", fontsize=8.3)

    # Sixth panel: compact tabular summary of normality diagnostics
    ax_tbl = axes_flat[5]
    ax_tbl.axis("off")
    ax_tbl.set_title("Summary of Normality Diagnostics", pad=10)

    col_labels = ["n", "Mean", "SD", "Kurt.", "KS D", "Shapiro p"]
    cell_text = [
        [
            str(row["n"]),
            f"{row['sample_mean']:+.3f}",
            f"{row['sample_std']:.3f}",
            f"{row['excess_kurtosis']:+.3f}",
            f"{row['ks_stat']:.3f}",
            f"{row['shapiro_pvalue']:.3f}",
        ]
        for row in metrics
    ]
    table = ax_tbl.table(
        cellText=cell_text,
        colLabels=col_labels,
        colWidths=[0.11, 0.17, 0.15, 0.17, 0.16, 0.24],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    table.scale(1.0, 1.65)
    for (r_idx, _c_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#D5D8DC")
        if r_idx == 0:
            cell.set_facecolor(PALETTE["navy"])
            cell.set_text_props(color="white", fontweight="bold")
        elif r_idx % 2 == 0:
            cell.set_facecolor("#F4F6F7")

    fig.suptitle(
        r"Central Limit Theorem (CLT) Simulation for $U[0, 1]$: Normal Q-Q Plots",
        fontsize=13.2,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    saved_path = save_figure(fig, filename)
    return str(saved_path)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for standalone script execution."""
    parser = argparse.ArgumentParser(description="CLT simulation for U[0, 1].")
    parser.add_argument("--m", type=int, default=DEFAULT_M, help=f"Replications per n (default: {DEFAULT_M}).")
    parser.add_argument("--seed", type=int, default=CLT_SEED, help=f"Random seed (default: {CLT_SEED}).")
    return parser.parse_args()


def main() -> None:
    """Execute Task 3 CLT simulation, save figures and JSON summary, and print diagnostics."""
    args = parse_args()
    result = simulate_clt_uniform(n_values=DEFAULT_N_VALUES, m=args.m, seed=args.seed)
    hist_path = plot_clt_histograms(result)
    qq_path = plot_clt_qq(result)

    json_payload = {
        "task": "Task 3 - CLT Simulation (Uniform[0, 1])",
        "distribution": "Uniform(0, 1)",
        "theoretical_mean": UNIFORM_MEAN,
        "theoretical_variance": UNIFORM_VARIANCE,
        "n_values": result["n_values"],
        "m": result["m"],
        "seed": result["seed"],
        "metrics": result["metrics"],
    }
    json_path = save_json(json_payload, "clt_uniform_summary.json")

    print("=== Task 3: CLT Simulation (Uniform[0, 1]) ===")
    print(f"n_values = {result['n_values']}, m = {result['m']:,}, seed = {result['seed']}")
    header = f"{'n':>4} | {'Mean':>7} | {'SD':>6} | {'Skew':>7} | {'Kurt':>7} | {'KS D':>6} | {'KS p':>6} | {'Shapiro p':>9}"
    print(header)
    print("-" * len(header))
    for row in result["metrics"]:
        print(
            f"{row['n']:>4d} | {row['sample_mean']:>+7.4f} | {row['sample_std']:>6.4f} "
            f"| {row['skewness']:>+7.4f} | {row['excess_kurtosis']:>+7.4f} "
            f"| {row['ks_stat']:>6.4f} | {row['ks_pvalue']:>6.4f} | {row['shapiro_pvalue']:>9.4f}"
        )
    print(f"Saved histogram: {hist_path}")
    print(f"Saved Q-Q plot : {qq_path}")
    print(f"Saved summary  : {json_path}")


if __name__ == "__main__":
    main()
