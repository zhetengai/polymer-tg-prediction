"""聚合物 Tg 预测：5折随机CV与结构簇GroupKFold"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from run_pipeline import DATA_PATH, LABEL, SEED, ensure_data

ROOT = Path(__file__).resolve().parents[1]
N_CLUSTERS = 50
N_SPLITS = 5


def load_data():
    ensure_data()
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if ".features." in c]
    df = df.dropna(subset=[LABEL])
    df = df.drop_duplicates(subset=["PSMILES"], keep="first")
    df = df[(df[LABEL] > 0) & (df[LABEL] <= 1000)].reset_index(drop=True)
    print("数据量:", len(df))
    print("结构描述符:", len(feature_cols))
    return df, df[feature_cols], df[LABEL]


def make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=0.0)),
        ("model", HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.05, max_depth=None,
            min_samples_leaf=10, random_state=SEED)),
    ])


def calculate_metrics(y_true, y_pred):
    return {
        "MAE_K": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_K": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def run_cv(name, splitter, split_groups, X, y, df, cluster_ids):
    fold_results = []
    oof_pred = np.full(len(y), np.nan)
    prediction_frames = []
    for fold, (train_idx, test_idx) in enumerate(
            splitter.split(X, y, split_groups), start=1):
        model = make_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(X.iloc[test_idx])
        actual = y.iloc[test_idx]
        metrics = calculate_metrics(actual, pred)
        train_groups = set(cluster_ids[train_idx])
        test_groups = set(cluster_ids[test_idx])
        shared = train_groups & test_groups
        seen_ratio = np.isin(cluster_ids[test_idx], list(train_groups)).mean()
        if name == "cluster_group_kfold":
            assert len(shared) == 0, f"Fold {fold} 出现结构簇重叠"
        fold_results.append({
            "fold": fold,
            "train_rows": len(train_idx),
            "test_rows": len(test_idx),
            "train_clusters": len(train_groups),
            "test_clusters": len(test_groups),
            "shared_clusters": len(shared),
            "test_rows_in_train_seen_clusters_pct": round(float(seen_ratio * 100), 2),
            **metrics,
        })
        oof_pred[test_idx] = pred
        frame = df.iloc[test_idx][["PSMILES", LABEL]].copy()
        frame["method"] = name
        frame["fold"] = fold
        frame["cluster_id"] = cluster_ids[test_idx]
        frame["predicted_Tg_K"] = pred
        frame["error_K"] = pred - actual.to_numpy()
        frame["absolute_error_K"] = np.abs(frame["error_K"])
        prediction_frames.append(frame)
        print(f"{name} | Fold {fold} | test={len(test_idx)} | "
              f"MAE={metrics['MAE_K']:.2f} | RMSE={metrics['RMSE_K']:.2f} | "
              f"R2={metrics['R2']:.4f} | shared_clusters={len(shared)}")
    assert not np.isnan(oof_pred).any(), "存在未获得验证预测的样本"
    digits = {"MAE_K": 2, "RMSE_K": 2, "R2": 4}
    summary = {}
    for key in digits:
        values = np.array([r[key] for r in fold_results])
        summary[key] = {
            "mean": round(float(values.mean()), digits[key]),
            "std": round(float(values.std(ddof=1)), digits[key]),
        }
    pooled = calculate_metrics(y.to_numpy(), oof_pred)
    return {
        "folds": fold_results,
        "mean_std": summary,
        "pooled_oof_metrics": {k: round(v, 4) for k, v in pooled.items()},
        "predictions": prediction_frames,
    }


def main():
    df, X, y = load_data()
    X_cluster = SimpleImputer(strategy="median").fit_transform(X)
    X_cluster = RobustScaler().fit_transform(X_cluster)
    cluster_ids = KMeans(n_clusters=N_CLUSTERS, n_init=10,
                         random_state=SEED).fit_predict(X_cluster)
    print("\n结构簇数量:", len(np.unique(cluster_ids)))
    print("\n========== 普通随机5折CV ==========")
    random_result = run_cv("random_kfold",
                           KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
                           None, X, y, df, cluster_ids)
    print("\n========== 结构簇GroupKFold ==========")
    group_result = run_cv("cluster_group_kfold",
                          GroupKFold(n_splits=N_SPLITS),
                          cluster_ids, X, y, df, cluster_ids)
    report = {
        "dataset_rows": len(df),
        "descriptor_count": X.shape[1],
        "n_clusters": N_CLUSTERS,
        "n_splits": N_SPLITS,
        "model": "HistGradientBoostingRegressor",
        "random_kfold": {k: random_result[k] for k in
                         ("folds", "mean_std", "pooled_oof_metrics")},
        "cluster_group_kfold": {k: group_result[k] for k in
                                ("folds", "mean_std", "pooled_oof_metrics")},
    }
    print("\n========== 五折CV汇总 ==========")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "cv_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    pd.concat(random_result["predictions"] + group_result["predictions"],
              ignore_index=True).to_csv(results_dir / "cv_predictions.csv", index=False)
    print("\n结果已保存:")
    print("results/cv_metrics.json")
    print("results/cv_predictions.csv")


if __name__ == "__main__":
    main()
