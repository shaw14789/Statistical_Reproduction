#!assets/env python3
"""Simulate why repeated standard controls cannot repair control mismatch.

The independent unit is the prompt.  The scalar response can represent any
prompt-level endpoint for which larger values indicate a larger contrast.  The
simulation is deliberately generic: it tests the statistical identification
claim behind the U/M/W design rather than reproducing one empirical dataset.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from audit_panel_alignment import require_matplotlib_panel_alignment


SEED = 20261014
N_PROMPTS = 160
MC_TRIALS = 5000
U_REPEATS = (1, 2, 3, 5, 10, 20)
M_REPEATS = 3
W_REPEATS = 3
SENSITIVITY_MC_TRIALS = 2500
SENSITIVITY_DECODER_MEANS = (-0.020, -0.010, -0.005, 0.000, 0.005, 0.010, 0.020)
SENSITIVITY_KEY_MEANS = (0.000, 0.003, 0.010)
SENSITIVITY_DECODER_SD = (0.006, 0.012, 0.024)
SENSITIVITY_RESPONSE_SD = (0.0125, 0.025, 0.050)
SENSITIVITY_U_REPEATS = (1, 5, 20)


@dataclass(frozen=True)
class Scenario:
    name: str
    decoder_mean: float
    key_mean: float
    description: str


SCENARIOS = (
    Scenario(
        "valid_control_null",
        decoder_mean=0.000,
        key_mean=0.000,
        description="Standard U is valid and the population keyed increment is zero.",
    ),
    Scenario(
        "mismatch_null_mild",
        decoder_mean=0.005,
        key_mean=0.000,
        description="A small decoder shift is present and the population keyed increment is zero.",
    ),
    Scenario(
        "mismatch_null_strong",
        decoder_mean=0.010,
        key_mean=0.000,
        description="A larger decoder shift is present and the population keyed increment is zero.",
    ),
    Scenario(
        "mismatch_nonzero",
        decoder_mean=0.005,
        key_mean=0.003,
        description="A small decoder shift and a nonzero population keyed increment are both present.",
    ),
)


SIGMA_PROMPT = 0.080
SIGMA_DECODER_HETEROGENEITY = 0.012
SIGMA_KEY_HETEROGENEITY = 0.006
SIGMA_RESPONSE = 0.025


def paired_interval(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return trial-wise means and 95% t intervals across prompts."""
    means = values.mean(axis=1)
    sem = values.std(axis=1, ddof=1) / math.sqrt(values.shape[1])
    critical = stats.t.ppf(0.975, df=values.shape[1] - 1)
    return means, means - critical * sem, means + critical * sem


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    z = stats.norm.ppf(0.975)
    phat = successes / total
    denominator = 1.0 + z * z / total
    center = (phat + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt(phat * (1.0 - phat) / total + z * z / (4.0 * total * total)) / denominator
    return center - radius, center + radius


def summarize_estimator(
    scenario: Scenario,
    repeat_u: int,
    estimator: str,
    estimates: np.ndarray,
    ci_low: np.ndarray,
    ci_high: np.ndarray,
) -> dict[str, float | int | str]:
    target = scenario.key_mean
    covered = (ci_low <= target) & (target <= ci_high)
    rejected_zero = (ci_low > 0.0) | (ci_high < 0.0)
    coverage_low, coverage_high = wilson_interval(int(covered.sum()), len(covered))
    reject_low, reject_high = wilson_interval(int(rejected_zero.sum()), len(rejected_zero))
    return {
        "scenario": scenario.name,
        "decoder_mean": scenario.decoder_mean,
        "key_mean": scenario.key_mean,
        "repeat_u": repeat_u,
        "repeat_m": M_REPEATS,
        "repeat_w": W_REPEATS,
        "estimator": estimator,
        "mean_estimate": float(estimates.mean()),
        "empirical_bias_for_key_mean": float((estimates - target).mean()),
        "rmse_for_key_mean": float(np.sqrt(np.mean((estimates - target) ** 2))),
        "sampling_q025": float(np.quantile(estimates, 0.025)),
        "sampling_q975": float(np.quantile(estimates, 0.975)),
        "mean_ci_width": float(np.mean(ci_high - ci_low)),
        "coverage": float(covered.mean()),
        "coverage_wilson_low": coverage_low,
        "coverage_wilson_high": coverage_high,
        "reject_zero_rate": float(rejected_zero.mean()),
        "reject_zero_wilson_low": reject_low,
        "reject_zero_wilson_high": reject_high,
        "n_prompts": N_PROMPTS,
        "mc_trials": MC_TRIALS,
    }


def simulate() -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    scenario_seeds = np.random.SeedSequence(SEED).spawn(len(SCENARIOS))

    for scenario, scenario_seed in zip(SCENARIOS, scenario_seeds):
        rng = np.random.default_rng(scenario_seed)
        shape = (MC_TRIALS, N_PROMPTS)

        prompt_baseline = rng.normal(0.0, SIGMA_PROMPT, size=shape)
        decoder_effect = scenario.decoder_mean + rng.normal(
            0.0, SIGMA_DECODER_HETEROGENEITY, size=shape
        )
        key_effect = scenario.key_mean + rng.normal(
            0.0, SIGMA_KEY_HETEROGENEITY, size=shape
        )

        u_error = rng.normal(0.0, SIGMA_RESPONSE, size=shape + (max(U_REPEATS),))
        m_error = rng.normal(0.0, SIGMA_RESPONSE, size=shape + (M_REPEATS,))
        w_error = rng.normal(0.0, SIGMA_RESPONSE, size=shape + (W_REPEATS,))

        matched = prompt_baseline[..., None] + decoder_effect[..., None] + m_error
        watermarked = (
            prompt_baseline[..., None]
            + decoder_effect[..., None]
            + key_effect[..., None]
            + w_error
        )
        matched_difference = watermarked.mean(axis=2) - matched.mean(axis=2)
        matched_estimate, matched_low, matched_high = paired_interval(matched_difference)

        for repeat_u in U_REPEATS:
            standard = prompt_baseline[..., None] + u_error[..., :repeat_u]
            standard_difference = watermarked.mean(axis=2) - standard.mean(axis=2)
            standard_estimate, standard_low, standard_high = paired_interval(standard_difference)

            rows.append(
                summarize_estimator(
                    scenario,
                    repeat_u,
                    "repeated_standard_U",
                    standard_estimate,
                    standard_low,
                    standard_high,
                )
            )
            rows.append(
                summarize_estimator(
                    scenario,
                    repeat_u,
                    "mechanism_matched_M",
                    matched_estimate,
                    matched_low,
                    matched_high,
                )
            )

        del prompt_baseline, decoder_effect, key_effect, u_error, m_error, w_error
        del matched, watermarked, matched_difference

    return pd.DataFrame(rows)


def simulate_sensitivity_grid() -> pd.DataFrame:
    """Evaluate control alignment over a symmetric, non-fitted parameter grid."""
    rows: list[dict[str, float | int | str]] = []
    rng = np.random.default_rng(SEED + 1)
    shape = (SENSITIVITY_MC_TRIALS, N_PROMPTS)
    critical = stats.t.ppf(0.975, df=N_PROMPTS - 1)

    for decoder_mean in SENSITIVITY_DECODER_MEANS:
        for key_mean in SENSITIVITY_KEY_MEANS:
            for decoder_sd in SENSITIVITY_DECODER_SD:
                for response_sd in SENSITIVITY_RESPONSE_SD:
                    decoder_effect = decoder_mean + rng.normal(0.0, decoder_sd, size=shape)
                    key_effect = key_mean + rng.normal(0.0, SIGMA_KEY_HETEROGENEITY, size=shape)
                    w_error = rng.normal(0.0, response_sd / math.sqrt(W_REPEATS), size=shape)
                    m_error = rng.normal(0.0, response_sd / math.sqrt(M_REPEATS), size=shape)
                    matched_difference = key_effect + w_error - m_error

                    for repeat_u in SENSITIVITY_U_REPEATS:
                        u_error = rng.normal(0.0, response_sd / math.sqrt(repeat_u), size=shape)
                        standard_difference = decoder_effect + key_effect + w_error - u_error
                        for estimator, values in (
                            ("repeated_standard_U", standard_difference),
                            ("mechanism_matched_M", matched_difference),
                        ):
                            estimates = values.mean(axis=1)
                            sem = values.std(axis=1, ddof=1) / math.sqrt(N_PROMPTS)
                            low = estimates - critical * sem
                            high = estimates + critical * sem
                            coverage = np.mean((low <= key_mean) & (key_mean <= high))
                            rejection = np.mean((low > 0.0) | (high < 0.0))
                            rows.append(
                                {
                                    "decoder_mean": decoder_mean,
                                    "key_mean": key_mean,
                                    "decoder_heterogeneity_sd": decoder_sd,
                                    "response_sd": response_sd,
                                    "repeat_u": repeat_u,
                                    "repeat_m": M_REPEATS,
                                    "repeat_w": W_REPEATS,
                                    "estimator": estimator,
                                    "mean_estimate": float(estimates.mean()),
                                    "bias_for_key_mean": float((estimates - key_mean).mean()),
                                    "coverage": float(coverage),
                                    "reject_zero_rate": float(rejection),
                                    "mean_ci_width": float(np.mean(high - low)),
                                    "n_prompts": N_PROMPTS,
                                    "mc_trials": SENSITIVITY_MC_TRIALS,
                                }
                            )
    return pd.DataFrame(rows)


def percent_axis(axis: mpl.axes.Axes) -> None:
    axis.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0, decimals=0))
    axis.set_ylim(-0.02, 1.02)


def plot_results(summary: pd.DataFrame, figure_dir: Path) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )

    colors = {
        "standard": "#B85C38",
        "matched": "#287D8E",
        "strong": "#7A3E65",
        "neutral": "#666666",
    }
    repeats = np.asarray(U_REPEATS)
    if np.any(repeats <= 0):
        raise ValueError("Log-scaled repeat counts must be strictly positive.")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), constrained_layout=True)

    panel_a = summary[summary["scenario"] == "mismatch_nonzero"]
    for estimator, label, color, marker in (
        ("repeated_standard_U", "Repeated standard U", colors["standard"], "o"),
        ("mechanism_matched_M", "Mechanism-matched M", colors["matched"], "s"),
    ):
        data = panel_a[panel_a["estimator"] == estimator].sort_values("repeat_u")
        center = data["mean_estimate"].to_numpy()
        lower = center - data["sampling_q025"].to_numpy()
        upper = data["sampling_q975"].to_numpy() - center
        axes[0].errorbar(
            repeats,
            center,
            yerr=np.vstack([lower, upper]),
            color=color,
            marker=marker,
            markersize=3.5,
            linewidth=1.2,
            capsize=2.2,
            label=label,
        )
    axes[0].axhline(0.003, color=colors["neutral"], linewidth=0.9, linestyle="--")
    axes[0].set_ylim(-0.001, 0.021)
    axes[0].text(
        1.05,
        0.0191,
        "Repeated standard U",
        ha="left",
        va="center",
        color=colors["standard"],
        fontsize=6.5,
    )
    axes[0].text(
        1.05,
        0.0162,
        "Mechanism-matched M",
        ha="left",
        va="center",
        color=colors["matched"],
        fontsize=6.5,
    )
    axes[0].set_ylabel("Estimated conditional keyed increment")
    axes[0].set_title("Estimator target and sampling range", pad=6)

    for estimator, label, color, marker in (
        ("repeated_standard_U", "Repeated standard U", colors["standard"], "o"),
        ("mechanism_matched_M", "Mechanism-matched M", colors["matched"], "s"),
    ):
        data = panel_a[panel_a["estimator"] == estimator].sort_values("repeat_u")
        y = data["coverage"].to_numpy()
        yerr = np.vstack(
            [
                y - data["coverage_wilson_low"].to_numpy(),
                data["coverage_wilson_high"].to_numpy() - y,
            ]
        )
        axes[1].errorbar(
            repeats,
            y,
            yerr=yerr,
            color=color,
            marker=marker,
            markersize=3.5,
            linewidth=1.2,
            capsize=2.2,
            label=label,
        )
    axes[1].axhline(0.95, color=colors["neutral"], linewidth=0.9, linestyle="--")
    axes[1].text(19.5, 0.925, "Nominal 95%", ha="right", va="top", color=colors["neutral"])
    percent_axis(axes[1])
    axes[1].set_ylabel("Coverage of true conditional keyed mean")
    axes[1].set_title("More U repeats do not restore coverage", pad=6)

    null_specs = (
        ("mismatch_null_mild", "Standard U: decoding mean 0.005", colors["standard"], "o"),
        ("mismatch_null_strong", "Standard U: decoding mean 0.010", colors["strong"], "^"),
    )
    for scenario_name, label, color, marker in null_specs:
        data = summary[
            (summary["scenario"] == scenario_name)
            & (summary["estimator"] == "repeated_standard_U")
        ].sort_values("repeat_u")
        y = data["reject_zero_rate"].to_numpy()
        yerr = np.vstack(
            [
                y - data["reject_zero_wilson_low"].to_numpy(),
                data["reject_zero_wilson_high"].to_numpy() - y,
            ]
        )
        axes[2].errorbar(
            repeats,
            y,
            yerr=yerr,
            color=color,
            marker=marker,
            markersize=3.5,
            linewidth=1.2,
            capsize=2.2,
            label=label,
        )
    matched_null = summary[
        (summary["scenario"] == "mismatch_null_mild")
        & (summary["estimator"] == "mechanism_matched_M")
    ].sort_values("repeat_u")
    y = matched_null["reject_zero_rate"].to_numpy()
    axes[2].plot(
        repeats,
        y,
        color=colors["matched"],
        marker="s",
        markersize=3.5,
        linewidth=1.2,
        label="Matched M: either decoding mean",
    )
    axes[2].axhline(0.05, color=colors["neutral"], linewidth=0.9, linestyle="--")
    axes[2].text(19.5, 0.07, "Nominal 5%", ha="right", va="bottom", color=colors["neutral"])
    percent_axis(axes[2])
    axes[2].set_ylabel("False keyed-attribution rate")
    axes[2].set_title("Precision can reinforce wrong attribution", pad=6)
    axes[2].legend(loc="center right", bbox_to_anchor=(1.0, 0.43), handlelength=1.7)

    for label, axis in zip("abc", axes):
        axis.set_xscale("log")
        axis.set_xticks(repeats, [str(value) for value in repeats])
        axis.set_xlabel("Number of standard U repeats per prompt")
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.75)
        axis.text(
            -0.17,
            1.08,
            label,
            transform=axis.transAxes,
            fontsize=8,
            fontweight="bold",
            va="top",
            ha="left",
        )

    figure_dir.mkdir(parents=True, exist_ok=True)
    stem = figure_dir / "figure_control_mismatch_simulation"
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=stem.with_suffix(".alignment.json"),
        overlay_svg=stem.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_report(summary: pd.DataFrame, sensitivity: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    focus = summary[
        summary["scenario"].isin(
            ["mismatch_nonzero", "mismatch_null_mild", "mismatch_null_strong"]
        )
    ]
    focus.to_csv(output_dir / "control_mismatch_simulation_summary.csv", index=False)
    summary.to_csv(output_dir / "control_mismatch_simulation_all_results.csv", index=False)
    sensitivity.to_csv(output_dir / "control_mismatch_sensitivity_grid.csv", index=False)

    config = {
        "seed": SEED,
        "n_prompts": N_PROMPTS,
        "mc_trials": MC_TRIALS,
        "u_repeats": list(U_REPEATS),
        "m_repeats": M_REPEATS,
        "w_repeats": W_REPEATS,
        "sigma_prompt": SIGMA_PROMPT,
        "sigma_decoder_heterogeneity": SIGMA_DECODER_HETEROGENEITY,
        "sigma_key_heterogeneity": SIGMA_KEY_HETEROGENEITY,
        "sigma_response": SIGMA_RESPONSE,
        "scenarios": [asdict(scenario) for scenario in SCENARIOS],
        "independent_unit": "prompt",
        "interval": "two-sided 95% t interval across prompt-level paired differences",
        "sensitivity_grid": {
            "mc_trials": SENSITIVITY_MC_TRIALS,
            "decoder_means": list(SENSITIVITY_DECODER_MEANS),
            "key_means": list(SENSITIVITY_KEY_MEANS),
            "decoder_heterogeneity_sd": list(SENSITIVITY_DECODER_SD),
            "response_sd": list(SENSITIVITY_RESPONSE_SD),
            "u_repeats": list(SENSITIVITY_U_REPEATS),
            "selection": "symmetric generic grid; parameters were not fitted to watermark outputs",
        },
    }
    (output_dir / "simulation_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    def row(scenario: str, repeat_u: int, estimator: str) -> pd.Series:
        return summary[
            (summary["scenario"] == scenario)
            & (summary["repeat_u"] == repeat_u)
            & (summary["estimator"] == estimator)
        ].iloc[0]

    lines = [
        "# Controlled simulation of repeated-control mismatch",
        "",
        "The simulation used 5,000 Monte Carlo studies with 160 prompts per study. "
        "W and M each had three repetitions; standard U had 1, 2, 3, 5, 10, or 20. "
        "All inference treated the prompt as the independent unit.",
        "",
        "## Key results",
        "",
    ]
    for repeat_u in (1, 5, 20):
        standard = row("mismatch_nonzero", repeat_u, "repeated_standard_U")
        matched = row("mismatch_nonzero", repeat_u, "mechanism_matched_M")
        lines.append(
            f"- With separable-decoding mean 0.005 and true keyed mean 0.003, R_U={repeat_u}: "
            f"standard-U estimate {standard.mean_estimate:+.5f}, bias "
            f"{standard.empirical_bias_for_key_mean:+.5f}, coverage {standard.coverage:.3f}; "
            f"matched-M estimate {matched.mean_estimate:+.5f}, bias "
            f"{matched.empirical_bias_for_key_mean:+.5f}, coverage {matched.coverage:.3f}."
        )
    lines.extend(["", "## False keyed attribution under a zero keyed mean", ""])
    for scenario in ("mismatch_null_mild", "mismatch_null_strong"):
        d_mean = row(scenario, 1, "repeated_standard_U").decoder_mean
        values = []
        for repeat_u in (1, 5, 20):
            result = row(scenario, repeat_u, "repeated_standard_U")
            values.append(f"R_U={repeat_u}: {result.reject_zero_rate:.3f}")
        matched = row(scenario, 1, "mechanism_matched_M")
        lines.append(
            f"- Decoder mean {d_mean:.3f}: standard U " + ", ".join(values) +
            f"; mechanism-matched M {matched.reject_zero_rate:.3f}."
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "The simulation establishes an identification property of the specified data-generating "
            "process. It does not estimate the empirical decoder or keyed effects of a particular "
            "watermark. Its role is to show that repetition changes variance while an unmatched "
            "control retains the decoder component in the estimand.",
            "",
        ]
    )
    matched_grid = sensitivity[sensitivity["estimator"] == "mechanism_matched_M"]
    mismatched_grid = sensitivity[
        (sensitivity["estimator"] == "repeated_standard_U")
        & (sensitivity["decoder_mean"] != 0.0)
    ]
    valid_grid = sensitivity[
        (sensitivity["estimator"] == "repeated_standard_U")
        & (sensitivity["decoder_mean"] == 0.0)
    ]
    lines.extend(
        [
            "## Wide parameter sensitivity",
            "",
            "The non-fitted grid crosses seven signed separable-decoding means, three keyed means, "
            "three decoding-heterogeneity scales, three response-noise scales, and three "
            "standard-U repeat counts. It contains "
            f"{len(sensitivity):,} estimator cells.",
            "",
            f"- Matched-M coverage range: {matched_grid.coverage.min():.3f}--{matched_grid.coverage.max():.3f}; "
            f"maximum absolute bias: {matched_grid.bias_for_key_mean.abs().max():.5f}.",
            f"- Standard-U coverage with an aligned separable-decoding mean of zero: "
            f"{valid_grid.coverage.min():.3f}--{valid_grid.coverage.max():.3f}.",
            f"- Standard-U coverage under nonzero separable-decoding mismatch: "
            f"{mismatched_grid.coverage.min():.3f}--{mismatched_grid.coverage.max():.3f}; "
            "bias follows the signed separable-decoding shift.",
            "",
            "The full grid is in `control_mismatch_sensitivity_grid.csv`.",
            "",
        ]
    )
    (output_dir / "CONTROL_MISMATCH_SIMULATION_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/control_mismatch_simulation"),
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("figures/control_mismatch_simulation"),
    )
    args = parser.parse_args()

    summary = simulate()
    sensitivity = simulate_sensitivity_grid()
    write_report(summary, sensitivity, args.output_dir)
    plot_results(summary, args.figure_dir)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
