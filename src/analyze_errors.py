"""Step 5. 默认 LightGBM 的折外误差，以及一次训练折两端加权对照。"""

import json

import numpy as np
import pandas as pd

from explain_lightgbm import REPORTS, RESULTS, load_oof
from tune_lightgbm import DEFAULT_PARAMS, calculate_metrics, make_lgbm, summarize

LOW, HIGH = 300, 600
TG_EDGES = [-np.inf, 200, LOW, 400, 500, HIGH, 700, np.inf]
TG_BINS = ["<200", "200–300", "300–400", "400–500", "500–600", "600–700", "≥700"]


def fit_weighted(X, y, oof, splits):
    """只改训练样本权重。权重均值归一为 1，保持总权重不变。"""
    weighted = np.full(len(y), np.nan)
    fitted = np.zeros(len(y), dtype=int)
    for fold, (train, test) in enumerate(splits, 1):
        assert set(oof.cluster_id.iloc[train]).isdisjoint(oof.cluster_id.iloc[test])
        target = y.iloc[train]
        tail = (target < LOW) | (target >= HIGH)
        weights = np.where(tail, 2.0, 1.0)
        weights /= weights.mean()
        assert np.isclose(weights.sum(), len(train))
        model = make_lgbm(DEFAULT_PARAMS).fit(X.iloc[train], target, model__sample_weight=weights)
        weighted[test] = model.predict(X.iloc[test])
        fitted[test] += 1
        print(f"Fold {fold} | train tails {tail.sum()}/{len(train)} | "
              f"MAE {oof.LightGBM_default_abs_error.iloc[test].mean():.3f} -> "
              f"{np.abs(weighted[test] - y.iloc[test]).mean():.3f} K")
    assert (fitted == 1).all() and np.isfinite(weighted).all()
    return weighted


def cv_scores(y, pred, splits):
    folds = [{"fold": fold, "n": len(test), **calculate_metrics(y.iloc[test], pred[test])}
             for fold, (_, test) in enumerate(splits, 1)]
    return summarize(folds, pred, y)


def profile(g):
    baseline = g.default_pred_K - g.actual_K
    weighted = g.weighted_pred_K - g.actual_K
    return {
        "n": len(g), "median_Tg_K": float(g.actual_K.median()),
        "MAE_K": float(baseline.abs().mean()), "bias_K": float(baseline.mean()),
        "large_n": int(g.default_large.sum()), "large_pct": float(g.default_large.mean() * 100),
        "weighted_MAE_K": float(weighted.abs().mean()), "weighted_bias_K": float(weighted.mean()),
        "delta_MAE_K": float(weighted.abs().mean() - baseline.abs().mean()),
        "weighted_large_n": int(g.weighted_large.sum()),
    }


def breakdown(frame, key):
    groups = {name: profile(g) for name, g in frame.groupby(key, observed=True, dropna=False)}
    assert sum(r["n"] for r in groups.values()) == len(frame)
    assert sum(r["large_n"] for r in groups.values()) == frame.default_large.sum()
    assert sum(r["weighted_large_n"] for r in groups.values()) == frame.weighted_large.sum()
    return groups


def plot_errors(report):
    import matplotlib.pyplot as plt

    ink, teal, rust = "#16324A", "#007F89", "#BC4A20"
    table = pd.DataFrame(report["by_Tg_K"]).T
    names = [f"{t} K    ·    n = {n:,.0f}" for t, n in table.n.items()]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12, 5.4), layout="constrained")
    fig.suptitle("Held-out errors by experimental Tg", fontsize=17, weight="bold", color=ink)
    panels = [
        ("bias_K", "Default model bias", "Mean prediction − label  (K)"),
        ("delta_MAE_K", "Effect of doubling tail weights", "Weighted MAE − default MAE  (K)"),
    ]
    for ax, (col, title, label) in zip(axes, panels):
        values = table[col]
        colors = ink if col == "bias_K" else [teal if v < 0 else rust for v in values]
        bars = ax.barh(range(len(table)), values, height=.55, color=colors)
        ax.bar_label(bars, fmt="%+.2f", padding=4, color=ink)
        ax.axvline(0, color=ink, lw=.9)
        ax.set_yticks(range(len(table)), names)
        ax.set_title(title, color=ink, pad=10)
        ax.set_xlabel(label, color=ink, labelpad=8)
        ax.margins(x=.25)
        ax.tick_params(axis="y", length=0, colors=ink)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].invert_yaxis()
    REPORTS.mkdir(exist_ok=True)
    fig.savefig(REPORTS / "error_by_tg.png", dpi=160)
    plt.close(fig)


def main():
    df, X, y, oof, splits = load_oof()
    default = oof.LightGBM_default_pred.to_numpy()
    scores = cv_scores(y, default, splits)
    reference = json.loads((RESULTS / "lightgbm_tuning.json").read_text(encoding="utf-8"))
    assert scores["mean_std"] == reference["outer_cv"]["LightGBM_default"]["mean_std"]
    weighted = fit_weighted(X, y, oof, splits)
    err = np.abs(default - y)
    threshold = float(err.quantile(.90))
    # 用同一默认模型 P90 阈值检查两组，避免两边都固定为 10%。
    frame = pd.DataFrame({
        "row_index": df.index, "fold": oof.fold, "cluster_id": oof.cluster_id,
        "source": df["meta.source"], "actual_K": y, "default_pred_K": default,
        "weighted_pred_K": weighted, "default_large": err >= threshold,
        "weighted_large": np.abs(weighted - y) >= threshold,
    })
    regions = pd.cut(y, [-np.inf, LOW, HIGH, np.inf], right=False,
                     labels=["<300", "300–600", "≥600"])
    bins = pd.cut(y, TG_EDGES, labels=TG_BINS, right=False)
    clusters = pd.DataFrame.from_dict(breakdown(frame, "cluster_id"), orient="index")
    clusters["fold"] = frame.groupby("cluster_id").fold.first()
    for key in ["num_rings", "num_rotatable_bonds", "molecular_weight"]:
        col = f"fullpolymerlevel.features.{key}_sum_fullpolymerfeaturizer"
        clusters[f"median_unit_{key}"] = X[col].groupby(frame.cluster_id).median()
    assert clusters.index.is_unique and len(clusters) == reference["n_clusters"]
    bad = frame.default_large
    flagged = frame.weighted_large
    delta = (weighted - y).abs() - err
    region_folds = delta.groupby([regions, oof.fold], observed=True).mean().unstack()
    report = {
        "rule": "Training Tg < 300 K or >= 600 K gets 2x weight, normalized to mean 1 per fold.",
        "default": scores, "weighted": cv_scores(y, weighted, splits),
        "overall": profile(frame), "default_abs_error_P90_K": threshold,
        "default_large_MAE_K": float(err[bad].mean()), "default_rest_MAE_K": float(err[~bad].mean()),
        "default_large_share_total_abs_error_pct": float(100 * err[bad].sum() / err.sum()),
        "large_resolved": int((bad & ~flagged).sum()), "large_new": int((~bad & flagged).sum()),
        "by_region_K": breakdown(frame, regions), "by_Tg_K": breakdown(frame, bins),
        "delta_MAE_K_by_region_and_fold": region_folds.to_dict("index"),
        "by_source": breakdown(frame, "source"),
        "worst_default_row_indices": err.nlargest(10).index.tolist(),
    }
    assert bad.sum() - report["large_resolved"] + report["large_new"] == flagged.sum()
    plot_errors(report)
    frame.to_csv(RESULTS / "weighted_oof_predictions.csv", index=False)
    clusters.sort_index().to_csv(RESULTS / "error_by_cluster.csv", index_label="cluster_id",
                                  float_format="%.6f")
    (RESULTS / "error_analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for key in ("default", "weighted"):
        print(key, report[key]["mean_std"])
    print("P90 (K)", threshold, "large", int(bad.sum()), "->", int(flagged.sum()))
    print(pd.DataFrame(report["by_region_K"]).T.round(3).to_string())


if __name__ == "__main__":
    main()
