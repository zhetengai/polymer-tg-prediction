"""XGBoost / LightGBM / HistGradientBoosting
使用相同的5折结构簇GroupKFold进行比较。
"""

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
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from run_pipeline import DATA_PATH, LABEL, SEED, ensure_data

ROOT = Path(__file__).resolve().parents[1]
N_CLUSTERS = 50
N_SPLITS = 5

XGBRegressor = None
LGBMRegressor = None
IMPORT_ERRORS = {}

try:
    from xgboost import XGBRegressor
    print("XGBoost 导入成功")
except Exception as e:
    IMPORT_ERRORS["XGBoost"] = str(e)
    print("XGBoost 不可用:", repr(e))

try:
    from lightgbm import LGBMRegressor
    print("LightGBM 导入成功")
except Exception as e:
    IMPORT_ERRORS["LightGBM"] = str(e)
    print("LightGBM 不可用:", repr(e))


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


def make_pipeline(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=0.0)),
        ("model", estimator),
    ])


def build_models():
    models = {
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.05, max_depth=None,
            min_samples_leaf=10, random_state=SEED)
    }
    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            objective="reg:squarederror", tree_method="hist",
            n_jobs=-1, random_state=SEED, verbosity=0)
    if LGBMRegressor is not None:
        models["LightGBM"] = LGBMRegressor(
            n_estimators=600, learning_rate=0.05, num_leaves=31,
            max_depth=-1, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0,
            n_jobs=-1, random_state=SEED, verbosity=-1)
    return models


def calculate_metrics(y_true, pred):
    return {
        "MAE_K": float(mean_absolute_error(y_true, pred)),
        "RMSE_K": float(np.sqrt(mean_squared_error(y_true, pred))),
        "R2": float(r2_score(y_true, pred)),
    }


def evaluate_model(name, estimator, X, y, splits, groups):
    fold_results = []
    oof_pred = np.full(len(y), np.nan)
    prediction_frames = []
    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        model = make_pipeline(estimator.__class__(**estimator.get_params()))
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(X.iloc[test_idx])
        actual = y.iloc[test_idx].to_numpy()
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        assert train_groups.isdisjoint(test_groups), "检测到结构簇重叠"
        metrics = calculate_metrics(actual, pred)
        fold_results.append({
            "fold": fold, "train_rows": len(train_idx),
            "test_rows": len(test_idx), "test_clusters": len(test_groups),
            **metrics})
        oof_pred[test_idx] = pred
        print(f"{name} | Fold {fold} | MAE={metrics['MAE_K']:.2f} | "
              f"RMSE={metrics['RMSE_K']:.2f} | R2={metrics['R2']:.4f}")
        prediction_frames.append(pd.DataFrame({
            "row_index": test_idx, "fold": fold, "model": name,
            "actual_Tg_K": actual, "predicted_Tg_K": pred,
            "error_K": pred - actual,
            "absolute_error_K": np.abs(pred - actual)}))
    assert not np.isnan(oof_pred).any()
    summary = {}
    for key in ["MAE_K", "RMSE_K", "R2"]:
        values = np.array([r[key] for r in fold_results])
        summary[key] = {"mean": round(float(values.mean()), 2),
                        "std": round(float(values.std(ddof=1)), 2)}
    pooled = calculate_metrics(y.to_numpy(), oof_pred)
    return {"folds": fold_results, "mean_std": summary,
            "pooled_oof_metrics": {k: round(v, 4) for k, v in pooled.items()},
            "predictions": prediction_frames}


def main():
    df, X, y = load_data()
    X_cluster = SimpleImputer(strategy="median").fit_transform(X)
    X_cluster = RobustScaler().fit_transform(X_cluster)
    groups = KMeans(n_clusters=N_CLUSTERS, n_init=10,
                    random_state=SEED).fit_predict(X_cluster)
    splits = list(GroupKFold(n_splits=N_SPLITS).split(X, y, groups))
    report = {"method": "GroupKFold", "n_splits": N_SPLITS,
              "n_clusters": N_CLUSTERS,
              "unavailable_models": IMPORT_ERRORS, "models": {}}
    all_predictions = []
    for name, estimator in build_models().items():
        print(f"\n========== {name} ==========")
        result = evaluate_model(name, estimator, X, y, splits, groups)
        report["models"][name] = {k: result[k] for k in
                                  ("folds", "mean_std", "pooled_oof_metrics")}
        all_predictions.extend(result["predictions"])
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    pd.concat(all_predictions, ignore_index=True).to_csv(
        results_dir / "model_comparison_predictions.csv", index=False)
    print("\n========== 最终模型对比 ==========")
    for name, result in report["models"].items():
        m = result["mean_std"]
        print(f"{name}: MAE {m['MAE_K']['mean']}±{m['MAE_K']['std']} K | "
              f"RMSE {m['RMSE_K']['mean']}±{m['RMSE_K']['std']} | "
              f"R2 {m['R2']['mean']}±{m['R2']['std']}")
    print("\n结果已保存:")
    print("results/model_comparison.json")
    print("results/model_comparison_predictions.csv")


if __name__ == "__main__":
    main()
