"""Step 4. 逐折复现默认 LightGBM，只解释每折留出的样本。"""

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

from run_pipeline import LABEL, ROOT, SEED, ensure_data
from tune_lightgbm import DEFAULT_PARAMS, N_CLUSTERS, OUTER_SPLITS, load_data, make_lgbm

RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
CASES = {"PS": "[*]CC([*])c1ccccc1", "PDMS": "[*]O[Si]([*])(C)C"}


def load_oof():
    """按 PSMILES 对齐 Step 3B。全体 X 仅用于复核历史分组。"""
    expected = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    assert ensure_data()["sha256"] == expected["provenance"]["sha256"], "数据文件已变更"
    df, X, y = load_data()
    saved = pd.read_csv(RESULTS / "nested_cv_predictions.csv", index_col="PSMILES")
    assert len(saved) == len(df) and saved.index.is_unique and df.PSMILES.is_unique
    oof = saved.loc[df.PSMILES].reset_index()
    np.testing.assert_array_equal(oof[LABEL], y)
    np.testing.assert_allclose((oof.LightGBM_default_pred - y).abs(),
                               oof.LightGBM_default_abs_error, rtol=0, atol=1e-9)
    z = RobustScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    groups = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=SEED).fit_predict(z)
    np.testing.assert_array_equal(groups, oof.cluster_id, err_msg="与 Step 3B 簇号不一致")
    splits = list(GroupKFold(OUTER_SPLITS).split(X, y, groups))
    for fold, (train, test) in enumerate(splits, 1):
        assert set(groups[train]).isdisjoint(groups[test]), f"第 {fold} 折有簇重叠"
        np.testing.assert_array_equal(test, np.flatnonzero(oof.fold == fold))
    return df, X, y, oof, splits


def explain(X, y, oof, splits):
    # 各折被剔除的常量列贡献为 0，按列名放回原始描述符空间。
    phi = pd.DataFrame(0.0, index=X.index, columns=X.columns)
    base = np.full(len(y), np.nan)
    pred = np.full(len(y), np.nan)
    folds = []
    for fold, (train, test) in enumerate(splits, 1):
        model = make_lgbm(DEFAULT_PARAMS).fit(X.iloc[train], y.iloc[train])
        xt = model[:-1].transform(X.iloc[test])
        names = model[:-1].get_feature_names_out()
        booster = model[-1].booster_
        pred[test] = booster.predict(xt)
        np.testing.assert_allclose(pred[test], oof.LightGBM_default_pred.iloc[test],
                                   rtol=0, atol=1e-7, err_msg="未复现默认模型预测")
        contrib = booster.predict(xt, pred_contrib=True)
        assert contrib.shape == (len(test), len(names) + 1)
        phi.loc[test, names] = contrib[:, :-1]
        base[test] = contrib[:, -1]
        np.testing.assert_allclose(base[test], base[test[0]], rtol=0, atol=1e-9)
        record = {"fold": fold, "rows": len(test), "clusters": oof.cluster_id.iloc[test].nunique(),
                  "features": len(names), "base_K": float(base[test[0]]),
                  "MAE_K": float(np.abs(pred[test] - y.iloc[test]).mean())}
        folds.append(record)
        print(record)
    assert np.isfinite(pred).all() and np.isfinite(phi.to_numpy()).all()
    reconstructed = base + phi.to_numpy().sum(axis=1)
    np.testing.assert_allclose(reconstructed, pred, rtol=0, atol=1e-7)
    report = {
        "model": "LightGBM_default", "params": DEFAULT_PARAMS, "folds": folds,
        "rows": len(y), "mean_fold_MAE_K": float(np.mean([f["MAE_K"] for f in folds])),
        "max_abs_prediction_diff_K": float(np.max(np.abs(pred - oof.LightGBM_default_pred))),
        "max_abs_additivity_error_K": float(np.max(np.abs(reconstructed - pred))),
    }
    return phi, base, report


def case_record(i, df, X, oof, phi, base):
    row, saved = df.iloc[i], oof.iloc[i]
    scores = phi.iloc[i]
    top = scores.abs().nlargest(6).index
    medians = X.loc[oof.fold.ne(saved.fold), top].median()
    pred = float(saved.LightGBM_default_pred)
    return {
        "PSMILES": row.PSMILES, "polymer": row["meta.polymer"], "source": row["meta.source"],
        "fold": int(saved.fold), "cluster": int(saved.cluster_id),
        "n_measurements": int(row["meta.num_of_points"]), "range_K": row["meta.tg_range"],
        "reliability": row["meta.reliability"],
        "actual_K": float(row[LABEL]), "predicted_K": pred, "error_K": pred - float(row[LABEL]),
        "base_K": float(base[i]),
        "top": [{"feature": c, "value": float(X.at[i, c]), "train_median": float(medians[c]),
                 "shap_K": float(scores[c])}
                for c in top],
        "other_shap_K": float(scores.drop(top).sum()),
    }


def short_name(feature):
    level, key = feature.split(".features.")
    key = key.split("_sum_")[0].split("_sidechainfeaturizer")[0]
    part = {"fullpolymerlevel": "Unit", "backbonelevel": "Backbone",
            "sidechainlevel": "Side chain"}[level]
    label = {"sp2_carbon_count": "sp² count", "sp3_carbon_count": "sp³ count",
             "num_hbond_donors": "H-bond donors", "topological_surface_area": "TPSA",
             "max_estate_index": "max EState"}.get(key, key.removeprefix("num_").replace("_", " "))
    return f"{part}  ·  {label}"


def plot_explanations(stats, X, phi, cases):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, blue, red = "#16324A", "#007F89", "#C54E21"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#B6C6CC",
                         "text.color": ink, "axes.labelcolor": ink, "ytick.color": ink,
                         "xtick.color": "#536876", "ytick.major.size": 0})
    REPORTS.mkdir(exist_ok=True)
    top = stats.head(10)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.9), sharey=True,
                               width_ratios=(1, 1.5), layout="constrained")
    fig.suptitle(f"LightGBM    /    Global SHAP across {len(X):,} held-out predictions",
                 fontsize=16, weight="bold")
    bars = a.barh(range(len(top)), top.mean_abs_shap_K, color=ink, height=.52)
    a.bar_label(bars, fmt="%.2f", padding=5)
    a.set_yticks(range(len(top)), [short_name(c) for c in top.index])
    a.set_ylim(len(top)-.5, -.5)
    a.set_xlim(0, top.mean_abs_shap_K.max()*1.23)
    a.set_xlabel("Mean |SHAP|  (K)")
    a.set_title("Average impact", loc="left", pad=12)
    b.set_title("Direction of each contribution", loc="left", pad=12)
    b.axvline(0, color="#8797A9", lw=1)
    b.set_xlabel("SHAP  (K)     ·     negative lowers the prediction")
    rng = np.random.default_rng(SEED)
    cmap = LinearSegmentedColormap.from_list("rank", [blue, "#A7ADB3", red])
    for j, col in enumerate(top.index):
        rank = X[col].rank(pct=True)
        dots = b.scatter(phi[col], j + rng.uniform(-.26, .26, len(X)), s=4, lw=0,
                         c=rank, cmap=cmap, vmin=0, vmax=1, alpha=.55)
    colorbar = fig.colorbar(dots, ax=b, fraction=.035, pad=.02, shrink=.7)
    colorbar.set_ticks([0, 1], labels=["Low", "High"])
    colorbar.set_label("Feature rank within column")
    fig.savefig(REPORTS / "shap_global.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10.8, 7.6), layout="constrained", sharex=True)
    fig.suptitle("Two held-out predictions    /    Signed contributions to Tg",
                 fontsize=16, weight="bold")
    for ax, (name, case) in zip(axes, cases.items()):
        labels = [f"{short_name(v['feature'])}  =  {v['value']:.3g}" for v in case["top"]]
        values = [v["shap_K"] for v in case["top"]] + [case["other_shap_K"]]
        ax.set_title(f"{name}    ·    Base {case['base_K']:.2f} K    →    Predicted {case['predicted_K']:.2f} K"
                     f"    |    Observed {case['actual_K']:.2f} K    ({case['error_K']:+.2f} K)",
                     pad=10, fontsize=11, weight="bold")
        bars = ax.barh(range(len(values)), values, height=.6,
                       color=[blue if v < 0 else red for v in values])
        ax.bar_label(bars, fmt="%+.2f", padding=4)
        ax.set_yticks(range(len(values)), labels + ["All other descriptors (net)"])
        ax.invert_yaxis()
        ax.margins(x=.14)
        ax.axvline(0, color=ink, lw=.8)
    axes[-1].set_xlabel("SHAP  (K)     ·     contribution relative to the fold baseline")
    fig.savefig(REPORTS / "shap_cases.png", dpi=160)
    plt.close(fig)


def main():
    df, X, y, oof, splits = load_oof()
    phi, base, report = explain(X, y, oof, splits)
    ranks = X.rank()
    stats = pd.DataFrame({"mean_abs_shap_K": phi.abs().mean(),
                          "spearman_value_shap": ranks.corrwith(phi.rank()),
                          "spearman_value_tg": ranks.corrwith(y.rank())})
    for fold, (_, test) in enumerate(splits, 1):
        stats[f"fold_{fold}_mean_abs_shap_K"] = phi.iloc[test].abs().mean()
    stats = stats.sort_values("mean_abs_shap_K", ascending=False)
    unit = X.filter(regex=r"^fullpolymerlevel\.features\.")
    rings = unit.filter(like=".num_rings_").squeeze()
    aromatic = unit.filter(like=".num_aromatic_rings_").squeeze()
    mass = unit.filter(like=".molecular_weight_").squeeze()
    report["spearman_rings_aromatic"] = rings.corr(aromatic, method="spearman")
    report["spearman_rings_unit_mass"] = rings.corr(mass, method="spearman")
    report["source_counts"] = df["meta.source"].value_counts().to_dict()
    report["cases"] = {name: case_record(df.index[df.PSMILES == key].item(), df, X, oof, phi, base)
                       for name, key in CASES.items()}
    plot_explanations(stats, X, phi, report["cases"])
    print(stats.iloc[:12, :2].to_string())
    for name, case in report["cases"].items():
        print(name, f"predicted={case['predicted_K']:.2f} K, error={case['error_K']:+.2f} K")
    print("最大加和偏差 (K)", report["max_abs_additivity_error_K"])
    stats.to_csv(RESULTS / "shap_importance.csv", index_label="feature", float_format="%.8f")
    (RESULTS / "shap_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
