"""LightGBM嵌套GroupKFold调参
外层5折评估，内层4折选择参数。
只调整n_estimators、learning_rate、num_leaves。
"""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm
from lightgbm import LGBMRegressor

from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from run_pipeline import DATA_PATH, LABEL, SEED, ensure_data

ROOT = Path(__file__).resolve().parents[1]
N_CLUSTERS = 50
OUTER_SPLITS = 5
INNER_SPLITS = 4
PARAM_GRID = list(product([400, 600], [0.03, 0.05, 0.08], [15, 31]))
DEFAULT_PARAMS = {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 31}


def load_data():
    ensure_data()
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if ".features." in c]
    df = df.dropna(subset=[LABEL])
    df = df.drop_duplicates(subset=["PSMILES"], keep="first")
    df = df[(df[LABEL] > 0) & (df[LABEL] <= 1000)].reset_index(drop=True)
    print("数据量:", len(df))
    print("结构描述符:", len(feature_cols))
    print("LightGBM版本:", lightgbm.__version__)
    return df, df[feature_cols], df[LABEL]


def make_lgbm(params):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=0.0)),
        ("model", LGBMRegressor(
            objective="regression",
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            max_depth=-1, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0,
            n_jobs=-1, random_state=SEED, verbosity=-1)),
    ])


def make_hgb():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=0.0)),
        ("model", HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.05, max_depth=None,
            min_samples_leaf=10, random_state=SEED)),
    ])


def calculate_metrics(y_true, pred):
    return {"MAE_K": float(mean_absolute_error(y_true, pred)),
            "RMSE_K": float(np.sqrt(mean_squared_error(y_true, pred))),
            "R2": float(r2_score(y_true, pred))}


def search_params(X, y, groups, n_splits, stage):
    splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    records = []
    for n_estimators, learning_rate, num_leaves in PARAM_GRID:
        params = {"n_estimators": n_estimators,
                  "learning_rate": learning_rate, "num_leaves": num_leaves}
        fold_maes = []
        for train_idx, valid_idx in splits:
            assert set(groups[train_idx]).isdisjoint(groups[valid_idx]), "内层出现结构簇重叠"
            model = make_lgbm(params)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = model.predict(X.iloc[valid_idx])
            fold_maes.append(float(mean_absolute_error(y.iloc[valid_idx], pred)))
        records.append({"params": params,
                        "fold_MAE_K": [round(v, 3) for v in fold_maes],
                        "mean_MAE_K": round(float(np.mean(fold_maes)), 3),
                        "std_MAE_K": round(float(np.std(fold_maes, ddof=1)), 3)})
    records.sort(key=lambda x: x["mean_MAE_K"])
    best = records[0]
    print(f"\n{stage}")
    print("最优参数:", best["params"])
    print("内层CV MAE:", best["mean_MAE_K"])
    print("内层CV标准差:", best["std_MAE_K"])
    print("前三组参数:")
    for item in records[:3]:
        print(item)
    return best["params"], records


def summarize(folds, oof_pred, y):
    summary = {}
    for key in ["MAE_K", "RMSE_K", "R2"]:
        values = np.array([f[key] for f in folds])
        summary[key] = {"mean": round(float(values.mean()), 4),
                        "std": round(float(values.std(ddof=1)), 4)}
    pooled = calculate_metrics(y.to_numpy(), oof_pred)
    return {"folds": folds, "mean_std": summary,
            "pooled_oof_metrics": {k: round(v, 4) for k, v in pooled.items()}}


def main():
    df, X, y = load_data()
    X_cluster = SimpleImputer(strategy="median").fit_transform(X)
    X_cluster = RobustScaler().fit_transform(X_cluster)
    groups = KMeans(n_clusters=N_CLUSTERS, n_init=10,
                    random_state=SEED).fit_predict(X_cluster)
    outer_splits = list(GroupKFold(n_splits=OUTER_SPLITS).split(X, y, groups))
    model_names = ["HistGradientBoosting", "LightGBM_default", "LightGBM_tuned"]
    outer_results = {name: [] for name in model_names}
    oof_predictions = {name: np.full(len(y), np.nan) for name in model_names}
    all_predictions = []
    selected_params = []
    for fold, (train_idx, test_idx) in enumerate(outer_splits, start=1):
        print(f"\n========== 外层 Fold {fold} ==========")
        train_groups, test_groups = groups[train_idx], groups[test_idx]
        assert set(train_groups).isdisjoint(set(test_groups))
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        best_params, _ = search_params(X_train, y_train, train_groups,
                                       INNER_SPLITS, f"Fold {fold} 内层调参")
        selected_params.append({"fold": fold, "params": best_params})
        models = {"HistGradientBoosting": make_hgb(),
                  "LightGBM_default": make_lgbm(DEFAULT_PARAMS),
                  "LightGBM_tuned": make_lgbm(best_params)}
        fold_predictions = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            pred = model.predict(X.iloc[test_idx])
            actual = y.iloc[test_idx].to_numpy()
            metrics = calculate_metrics(actual, pred)
            outer_results[name].append({
                "fold": fold, "test_rows": len(test_idx),
                "test_clusters": len(set(test_groups)), **metrics})
            oof_predictions[name][test_idx] = pred
            fold_predictions[name] = pred
            print(f"{name}: MAE={metrics['MAE_K']:.2f} | "
                  f"RMSE={metrics['RMSE_K']:.2f} | R2={metrics['R2']:.4f}")
        frame = df.iloc[test_idx][["PSMILES", LABEL]].copy()
        frame["fold"] = fold
        frame["cluster_id"] = groups[test_idx]
        for name, pred in fold_predictions.items():
            frame[name + "_pred"] = pred
            frame[name + "_abs_error"] = np.abs(pred - y.iloc[test_idx].to_numpy())
        all_predictions.append(frame)
    outer_summary = {}
    for name in model_names:
        assert not np.isnan(oof_predictions[name]).any()
        outer_summary[name] = summarize(outer_results[name], oof_predictions[name], y)
    print("\n========== 嵌套CV最终结果 ==========")
    for name, result in outer_summary.items():
        m = result["mean_std"]
        print(f"{name}: MAE={m['MAE_K']['mean']}±{m['MAE_K']['std']} K | "
              f"RMSE={m['RMSE_K']['mean']}±{m['RMSE_K']['std']} | "
              f"R2={m['R2']['mean']}±{m['R2']['std']}")
    print("\n========== 全数据最终参数选择 ==========")
    final_params, final_records = search_params(X, y, groups, OUTER_SPLITS,
                                                "全数据5折参数搜索")
    report = {
        "method": "Nested GroupKFold", "dataset_rows": len(df),
        "descriptor_count": X.shape[1], "n_clusters": N_CLUSTERS,
        "outer_splits": OUTER_SPLITS, "inner_splits": INNER_SPLITS,
        "parameter_grid_size": len(PARAM_GRID),
        "parameter_grid": {"n_estimators": [400, 600],
                           "learning_rate": [0.03, 0.05, 0.08],
                           "num_leaves": [15, 31]},
        "outer_cv": outer_summary,
        "selected_params_by_outer_fold": selected_params,
        "final_full_data_search": {"best_params": final_params,
                                   "best_inner_cv": final_records[0],
                                   "top5": final_records[:5]},
    }
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "lightgbm_tuning.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    pd.concat(all_predictions, ignore_index=True).to_csv(
        results_dir / "nested_cv_predictions.csv", index=False)
    print("\n结果已保存:")
    print("results/lightgbm_tuning.json")
    print("results/nested_cv_predictions.csv")
    print("\n全数据搜索最优参数（不作为独立验证或替换默认参数的依据）:", final_params)


if __name__ == "__main__":
    main()
