from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch


__all__ = [
    "build_pair_positions",
    "p_to_stars",
    "plot_target_vs_competitors",
]


def build_pair_positions(
    windows,
    competitors,
    competitor_labels,
    pair_step=1.0,
    window_gap=1.6,
):
    """Create x positions grouped by window and competitor."""
    positions     = {}
    xticks        = []
    xtick_labels  = []
    window_centers = []
    window_bounds = []
    x             = 0.0

    for window_ms in windows:
        first_center = x

        for competitor in competitors:
            positions[(window_ms, competitor)] = x
            xticks.append(x)
            xtick_labels.append(
                competitor_labels.get(competitor, competitor)
            )
            x += pair_step

        last_center = x - pair_step
        window_centers.append((first_center + last_center) / 2)
        window_bounds.append((first_center, last_center))
        x += window_gap

    separators = [
        (window_bounds[i][1] + window_bounds[i + 1][0]) / 2
        for i in range(len(window_bounds) - 1)
    ]

    return positions, xticks, xtick_labels, window_centers, separators


def p_to_stars(p):
    """Convert a corrected p-value to a significance label."""
    if pd.isna(p):
        return "n.s."
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    return "n.s."


def plot_target_vs_competitors(
    data_pct,
    stats,
    windows,
    target_model,
    competitors_plot,
    datasets,
    competitor_labels,
    model_labels,
    correction_col,
    title_prefix,
    output_prefix,
    font=13,
    output_dir="./",
    xtpad=-0.4,
    ymin=0,
    ymax=100,
    pair_offset=0.18,
    pair_width=0.28,
    target_color="#0072B2",
    competitor_color="#E69F00",
    rng=None,
):
    """Plot paired comparisons between one target model and competitors."""
    
    if not datasets:
        raise ValueError("datasets must contain at least one dataset.")
    if not windows:
        raise ValueError("windows must contain at least one window.")
    if not competitors_plot:
        raise ValueError(
            "competitors_plot must contain at least one competitor."
        )
    if correction_col not in stats.columns:
        raise KeyError(
            f"{correction_col!r} is not present in stats."
        )

    rng = np.random.default_rng(0) if rng is None else rng
    sns.set_style("whitegrid")

    (
        positions,
        xticks,
        xtick_labels,
        window_centers,
        separators,
    ) = build_pair_positions(
        windows,
        competitors_plot,
        competitor_labels,
    )

    fig, axes = plt.subplots(
        len(datasets),
        1,
        figsize=(12, 5.5 * len(datasets)),
        sharey=True,
        squeeze=False,
    )
    axes = axes.ravel()

    for ax, dataset in zip(axes, datasets):
        df_plot = data_pct[data_pct["dataset"].eq(dataset)].copy()

        for window_ms in windows:
            for competitor in competitors_plot:
                target_vals = df_plot[
                    df_plot["window_ms"].eq(window_ms)
                    & df_plot["model"].eq(target_model)
                ][["subject", "score_pct"]].rename(
                    columns={"score_pct": "target"}
                )
                competitor_vals = df_plot[
                    df_plot["window_ms"].eq(window_ms)
                    & df_plot["model"].eq(competitor)
                ][["subject", "score_pct"]].rename(
                    columns={"score_pct": "competitor"}
                )
                paired = target_vals.merge(
                    competitor_vals,
                    on="subject",
                    validate="one_to_one",
                ).dropna().sort_values("subject")

                if paired.empty:
                    continue

                center = positions[(window_ms, competitor)]
                x1     = center - pair_offset
                x2     = center + pair_offset
                y1     = paired["competitor"].to_numpy()
                y2     = paired["target"].to_numpy()

                for yy1, yy2 in zip(y1, y2):
                    ax.plot(
                        [x1, x2],
                        [yy1, yy2],
                        color="0.5",
                        alpha=0.18,
                        lw=0.7,
                        zorder=0,
                    )

                ax.boxplot(
                    y1,
                    positions=[x1],
                    widths=pair_width,
                    patch_artist=True,
                    showfliers=False,
                    boxprops={
                        "facecolor": competitor_color,
                        "alpha": 0.55,
                        "edgecolor": "black",
                        "linewidth": 1,
                    },
                    medianprops={"color": "black", "linewidth": 1.5},
                    whiskerprops={"color": "black", "linewidth": 1},
                    capprops={"color": "black", "linewidth": 1},
                )
                ax.boxplot(
                    y2,
                    positions=[x2],
                    widths=pair_width,
                    patch_artist=True,
                    showfliers=False,
                    boxprops={
                        "facecolor": target_color,
                        "alpha": 0.55,
                        "edgecolor": "black",
                        "linewidth": 1,
                    },
                    medianprops={"color": "black", "linewidth": 1.5},
                    whiskerprops={"color": "black", "linewidth": 1},
                    capprops={"color": "black", "linewidth": 1},
                )

                ax.scatter(
                    x1 + rng.normal(0, 0.005, len(y1)),
                    y1,
                    color=competitor_color,
                    edgecolor="black",
                    linewidth=0.3,
                    s=10,
                    alpha=0.95,
                    zorder=3,
                )
                ax.scatter(
                    x2 + rng.normal(0, 0.005, len(y2)),
                    y2,
                    color=target_color,
                    edgecolor="black",
                    linewidth=0.3,
                    s=10,
                    alpha=0.95,
                    zorder=3,
                )

                stat = stats[
                    stats["dataset"].eq(dataset)
                    & stats["window_ms"].eq(window_ms)
                    & stats["target_model"].eq(target_model)
                    & stats["competitor"].eq(competitor)
                ]

                if not stat.empty:
                    p_corr = stat[correction_col].iloc[0]
                    stars  = p_to_stars(p_corr)
                    y_bar  = max(y1.max(), y2.max()) + 3.0

                    ax.plot(
                        [x1, x1, x2, x2],
                        [
                            y_bar - 0.35,
                            y_bar,
                            y_bar,
                            y_bar - 0.35,
                        ],
                        color="black",
                        lw=1,
                    )
                    ax.text(
                        center,
                        y_bar + 0.25,
                        stars,
                        ha="center",
                        va="bottom",
                        fontsize=font - 1,
                    )

        ax.set_title(
            dataset,
            fontsize=font + 3,
            fontweight="bold",
        )
        ax.set_xlim(min(xticks) - 0.8, max(xticks) + 0.8)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(xticks)
        ax.set_xticklabels(
            xtick_labels,
            rotation=45,
            fontsize=font - 2,
        )
        ax.tick_params(
            axis="y",
            which="major",
            labelsize=font - 1,
        )

        for center, window_ms in zip(window_centers, windows):
            ax.text(
                center,
                xtpad,
                f"{window_ms} ms",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=font,
                fontweight="bold",
            )

        for x_sep in separators:
            ax.axvline(
                x_sep,
                color="k",
                linestyle="--",
                linewidth=1.2,
                zorder=0,
            )

        legend_handles = [
            Patch(
                facecolor=target_color,
                edgecolor="black",
                label=model_labels.get(target_model, target_model),
            ),
            Patch(
                facecolor=competitor_color,
                edgecolor="black",
                label="Competitor",
            ),
        ]
        ax.legend(
            handles=legend_handles,
            ncol=1,
            frameon=True,
            facecolor="white",
            edgecolor="0.8",
            framealpha=0.5,
            fontsize=font - 2,
        )
        ax.set_ylabel(
            "Balanced accuracy (%)",
            fontsize=font + 1,
        )

    sns.despine(trim=True)
    fig.suptitle(
        (
            f"{title_prefix}: "
            f"{model_labels.get(target_model, target_model)} "
            "vs Competitors"
        ),
        fontsize=font + 4,
        y=0.99,
    )
    fig.subplots_adjust(
        left=0.06,
        right=0.995,
        bottom=0.12,
        top=0.93,
        hspace=0.75,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (
        f"{output_prefix}_{target_model}_vs_competitors"
    )
    '''fig.savefig(
        output_path.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.03,
    )'''
    fig.savefig(
        output_path.with_suffix(".png"),
        dpi=100,
        bbox_inches="tight",
        pad_inches=0.03,
    )

    return fig, axes


