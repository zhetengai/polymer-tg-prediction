"""聚合物玻璃化转变温度 (Tg) 预测流水线。

数据: PolyMetriX Curated Glass Transition Temperature for Polymers (Zenodo, CC BY 4.0)
DOI: 10.5281/zenodo.14980914
一键复现: python src/run_pipeline.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = "https://zenodo.org/api/records/14980914/files/LAMALAB_CURATED_Tg_structured.csv/content"
DATA_PATH = ROOT / "data" / "LAMALAB_CURATED_Tg_structured.csv"
LABEL = "labels.Exp_Tg(K)"
SEED = 42


def ensure_data() -> dict:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        resp = requests.get(DATA_URL, timeout=120)
        resp.raise_for_status()
        DATA_PATH.write_bytes(resp.content)
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    return {"url": DATA_URL, "sha256": digest, "bytes": DATA_PATH.stat().st_size}


def metrics(y_true, y_pred) -> dict:
    return {
        "MAE_K": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE_K": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main() -> None:
    provenance = ensure_data()
    df = pd.read_csv(DATA_PATH)
    log = {"raw_rows": int(len(df)), "raw_cols": int(df.shape[1])}

    feature_cols = [c for c in df.columns if ".features." in c]
    log["descriptor_features"] = len(feature_cols)
    # 泄漏防控: meta.tg_values / tg_range / std / num_of_points / reliability
    # 均由标签聚合而来, 全部排除, 只用结构描述符。

    # --- 清洗 (口径逐项记录) ---
    df = df.dropna(subset=[LABEL])
    log["after_drop_missing_label"] = int(len(df))
    dup = int(df.duplicated(subset=["PSMILES"]).sum())
    df = df.drop_duplicates(subset=["PSMILES"], keep="first")
    log["duplicate_psmiles_removed"] = dup
    # 物理合理范围: Tg 实验值应在 0~1000 K; 超出视为录入异常
    bad = int(((df[LABEL] <= 0) | (df[LABEL] > 1000)).sum())
    df = df[(df[LABEL] > 0) & (df[LABEL] <= 1000)]
    log["tg_out_of_range_removed"] = bad
    log["clean_rows"] = int(len(df))
    log["tg_K"] = {
        "min": round(float(df[LABEL].min()), 1),
        "median": round(float(df[LABEL].median()), 1),
        "mean": round(float(df[LABEL].mean()), 1),
        "max": round(float(df[LABEL].max()), 1),
    }
    log["feature_missing_cells"] = int(df[feature_cols].isna().sum().sum())
    same_features = df[feature_cols].duplicated(keep=False)
    log["unique_descriptor_vectors"] = len(df[feature_cols].drop_duplicates())
    log["identical_descriptor_row_indices"] = np.flatnonzero(same_features).tolist()

    X, y = df[feature_cols], df[LABEL]
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, df.index, test_size=0.2, random_state=SEED
    )
    log["train_rows"], log["test_rows"] = int(len(X_tr)), int(len(X_te))

    # 预处理只在训练集拟合 (中位数填补 + 常量特征剔除), 防泄漏
    def make(model):
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(threshold=0.0)),
            ("model", model),
        ])

    models = {
        "DummyMean": DummyRegressor(strategy="mean"),
        "RandomForest": make(RandomForestRegressor(
            n_estimators=500, n_jobs=-1, random_state=SEED)),
        "HistGradientBoosting": make(HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.05, max_depth=None,
            min_samples_leaf=10, random_state=SEED)),
    }

    results, preds = {}, {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        preds[name] = pred
        results[name] = metrics(y_te, pred)
        print(name, results[name])

    best = min((k for k in results if k != "DummyMean"),
               key=lambda k: results[k]["MAE_K"])

    # --- 误差分析 (用最优模型) ---
    test = df.loc[idx_te].copy()
    test["pred"] = preds[best]
    test["abs_err"] = (test[LABEL] - test["pred"]).abs()
    test["err"] = test["pred"] - test[LABEL]
    worst = test.nlargest(max(10, len(test) // 10), "abs_err")
    rest = test.drop(worst.index)

    def profile(frame):
        return {
            "n": int(len(frame)),
            "Tg_median_K": round(float(frame[LABEL].median()), 1),
            "MAE_K": round(float(frame["abs_err"].mean()), 2),
        }

    by_source = (
        test.groupby("meta.source")
        .apply(lambda g: pd.Series(profile(g)), include_groups=False)
        .sort_values("MAE_K", ascending=False)
    )
    test["tg_bin"] = pd.qcut(test[LABEL], 4)
    by_tg = test.groupby("tg_bin", observed=True).apply(
        lambda g: pd.Series(profile(g)), include_groups=False)
    by_tg["bias_K"] = test.groupby("tg_bin", observed=True)["err"].mean().round(2)

    key_feats = [c for c in feature_cols if any(k in c for k in
                 ["molecular_weight_sum_fullpolymer", "num_aromatic_rings_sum_fullpolymer",
                  "num_rotatable_bonds_sum_fullpolymer", "num_hbond_donors_sum_fullpolymer"])]
    contrast = {}
    for c in key_feats:
        contrast[c.split(".")[-1]] = {
            "worst_decile_median": round(float(worst[c].median()), 2),
            "rest_median": round(float(rest[c].median()), 2),
        }

    # 随机森林特征重要性 (映射回剔除常量后的特征名)
    rf_pipe = models["RandomForest"]
    kept = [c for c, k in zip(feature_cols, rf_pipe.named_steps["var"].get_support()) if k]
    importance = pd.DataFrame({
        "feature": kept,
        "importance": rf_pipe.named_steps["model"].feature_importances_,
    }).sort_values("importance", ascending=False)
    log["features_after_variance_filter"] = len(kept)

    # --- 落盘 ---
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    out = {"provenance": provenance, "cleaning": log,
           "metrics": results, "best_model": best,
           "worst_decile": profile(worst), "rest": profile(rest),
           "contrast": contrast,
           "by_tg_quartile": {str(k): v for k, v in by_tg.to_dict("index").items()},
           "by_source": {str(k): v for k, v in by_source.to_dict("index").items()}}
    (ROOT / "results" / "metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    importance.to_csv(ROOT / "results" / "feature_importance.csv", index=False)
    test[["PSMILES", LABEL, "pred", "err", "abs_err", "meta.source"]] \
        .sort_values("abs_err", ascending=False) \
        .to_csv(ROOT / "results" / "test_predictions.csv", index=False)

    top5_rows = "\n".join(
        f"| `{r.feature.split('.')[-1]}` | {r.importance:.3f} |"
        for r in importance.head(5).itertuples()
    )
    report = f"""# Step 0 · 聚合物 Tg 预测的随机划分基线

本页记录单次随机划分。[项目总览](../README.md)给出结构簇验证、模型选择和折外误差。

## 问题
只用重复单元结构描述符，能否预测聚合物实验 Tg？给材料筛选一个可复现的基线。

## 数据
使用 [PolyMetriX Curated Tg](https://doi.org/10.5281/zenodo.14980914)（CC BY 4.0）。
原始 {log['raw_rows']} 条、{log['descriptor_features']} 个结构描述符，覆盖侧链、主链和完整重复单元。
标签缺失剔除后 {log['after_drop_missing_label']} 条，重复 PSMILES 去掉
{log['duplicate_psmiles_removed']} 条，Tg 不在 (0, 1000] K 范围内去掉
{log['tg_out_of_range_removed']} 条，最终 {log['clean_rows']} 条。
其中有 {log['unique_descriptor_vectors']} 种不同的描述符向量。保留 PSMILES 不同但向量相同的记录。
Tg 中位数 {log['tg_K']['median']} K，范围 {log['tg_K']['min']}–{log['tg_K']['max']} K。

## 方法
80/20 随机划分（seed=42，训练 {log['train_rows']} / 测试 {log['test_rows']}）。
排除所有 meta 字段，包括由标签聚合的 tg_values、tg_range、std 和 reliability。
中位数填补与常量特征剔除只在训练集拟合，剔除后剩
{log['features_after_variance_filter']} 个特征。随机森林使用 500 棵树。

## 结果（测试集）
| 模型 | MAE (K) | RMSE (K) | R² |
|---|---|---|---|
| 均值基线 | {results['DummyMean']['MAE_K']} | {results['DummyMean']['RMSE_K']} | {results['DummyMean']['R2']} |
| 随机森林 | {results['RandomForest']['MAE_K']} | {results['RandomForest']['RMSE_K']} | {results['RandomForest']['R2']} |
| HistGradientBoosting | {results['HistGradientBoosting']['MAE_K']} | {results['HistGradientBoosting']['RMSE_K']} | {results['HistGradientBoosting']['R2']} |

随机森林的不纯度重要性前五项见下表。这些分值不表示升温或降温的幅度。

| 字段 | 重要性 |
|---|---:|
{top5_rows}

## 误差分析
本次测试 MAE 最低的模型为 {best}。绝对误差最大的 {len(worst)} 条记录
MAE 为 {profile(worst)['MAE_K']} K，其余记录为 {profile(rest)['MAE_K']} K。
按测试集实验 Tg 分四组，最低组平均偏差为 {by_tg.iloc[0]['bias_K']:+.2f} K，
最高组为 {by_tg.iloc[-1]['bias_K']:+.2f} K。正值表示高估，负值表示低估。
详见[分组指标](../results/metrics.json)和[测试预测](../results/test_predictions.csv)。

## 局限
同一结构簇可以同时出现在随机训练集和测试集。这里比较了多个模型，
单次测试分数也不能作为选模后的独立验证。重复单元质量描述符无法给出
样品的实际链分子量，数据也缺少 DSC 升温速率等测试条件。
"""
    (ROOT / "reports" / "一页报告.md").write_text(report, encoding="utf-8")
    print("best:", best, "| report + results written")


if __name__ == "__main__":
    main()
