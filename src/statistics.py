import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

__all__ = ["bootstrap_ci",   "compute_pairwise_stats"]


def bootstrap_ci(values, n_boot=10_000, ci=95, rng=None):
    """Bootstrap the confidence interval of the mean paired difference."""
    rng = np.random.default_rng(0) if rng is None else rng
    values = np.asarray(values, dtype=float)

    if values.size == 0:
        raise ValueError("values must contain at least one element")

    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot = values[indices].mean(axis=1)
    percentiles = [(100 - ci) / 2, 100 - (100 - ci) / 2]
    return np.percentile(boot, percentiles)



def compute_pairwise_stats(
    data,
    modality,
    target_models,
    competitors,
    datasets,
    windows,
    rng=None,
    model_name=None,
):
    """Compare target models with competitors using matched subjects."""
    rng = np.random.default_rng(0) if rng is None else rng
    df = data.query("modality == @modality").copy()
    df["score_pct"] = 100 * df["score"].astype(float)
    rows = []

    for dataset in datasets:
        for window_ms in windows:
            for target_model in target_models:
                for competitor in competitors:
                    a = df.query(
                        "dataset == @dataset and "
                        "window_ms == @window_ms and "
                        "model == @target_model"
                    )[["subject", "score_pct"]].rename(
                        columns={"score_pct": "target"}
                    )
                    b = df.query(
                        "dataset == @dataset and "
                        "window_ms == @window_ms and "
                        "model == @competitor"
                    )[["subject", "score_pct"]].rename(
                        columns={"score_pct": "competitor"}
                    )
                    paired = a.merge(b, on="subject").dropna()

                    if paired.empty:
                        continue

                    delta = (
                        paired["target"].to_numpy()
                        - paired["competitor"].to_numpy()
                    )
                    ci_low, ci_high = bootstrap_ci(delta, rng=rng)
                    p_value = (
                        wilcoxon(
                            paired["target"],
                            paired["competitor"],
                            alternative="greater",
                        ).pvalue
                        if np.any(delta != 0)
                        else np.nan
                    )

                    rows.append(
                        {
                            "dataset": dataset,
                            "window_ms": window_ms,
                            "target_model": target_model,
                            "competitor": competitor,
                            "n_subjects": len(paired),
                            "target_mean": paired["target"].mean(),
                            "competitor_mean": paired["competitor"].mean(),
                            "mean_delta": delta.mean(),
                            "ci_low": ci_low,
                            "ci_high": ci_high,
                            "p_value": p_value,
                        }
                    )

    stats = pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "window_ms",
            "target_model",
            "competitor",
            "n_subjects",
            "target_mean",
            "competitor_mean",
            "mean_delta",
            "ci_low",
            "ci_high",
            "p_value",
        ],
    ).sort_values(["dataset", "window_ms", "target_model", "competitor"])

    # Store both corrections so figures can be regenerated with either criterion.
    stats["p_holm"] = np.nan
    stats["p_fdr_bh"] = np.nan
    valid_p = stats["p_value"].notna()

    if valid_p.any():
        stats.loc[valid_p, "p_holm"] = multipletests(
            stats.loc[valid_p, "p_value"], method="holm"
        )[1]
        stats.loc[valid_p, "p_fdr_bh"] = multipletests(
            stats.loc[valid_p, "p_value"], method="fdr_bh"
        )[1]

    stats["sig_holm"] = stats["p_holm"] < 0.01
    stats["sig_fdr_bh"] = stats["p_fdr_bh"] < 0.01

    if model_name is None:
        stats["competitor_name"] = stats["competitor"]
    else:
        stats["competitor_name"] = stats["competitor"].map(model_name).fillna(
            stats["competitor"]
        )

    return stats, df