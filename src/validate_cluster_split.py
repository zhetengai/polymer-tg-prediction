"""随机划分 vs 结构描述符聚类分组验证"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# 复用原项目的数据下载与路径配置
from run_pipeline import DATA_PATH, LABEL, SEED, ensure_data

ROOT = Path(__file__).resolve().parents[1]

N_CLUSTERS = 50
TEST_SIZE = 0.20


def load_data():
    """沿用原项目的数据清洗口径。"""

    ensure_data()
    df = pd.read_csv(DATA_PATH)

    feature_cols = [
        c for c in df.columns if ".features." in c
    ]

    df = df.dropna(subset=[LABEL])
    df = df.drop_duplicates(
        subset=["PSMILES"], keep="first"
    )
    df = df[
        (df[LABEL] > 0) & (df[LABEL] <= 1000)
    ].reset_index(drop=True)

    X = df[feature_cols]
    y = df[LABEL]

    print("数据量:", len(df))
    print("结构描述符数量:", len(feature_cols))

    return df, X, y


def make_model():
    """与原项目使用完全相同的模型参数。"""

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=0.0)),
        ("model", HistGradientBoostingRegressor(
            max_iter=600,
            learning_rate=0.05,
            max_depth=None,
            min_samples_leaf=10,
            random_state=SEED,
        )),
    ])


def evaluate(X, y, train_idx, test_idx):
    """只使用训练集拟合模型及预处理。"""

    model = make_model()

    model.fit(
        X.iloc[train_idx],
        y.iloc[train_idx]
    )

    pred = model.predict(X.iloc[test_idx])
    actual = y.iloc[test_idx]

    result = {
        "MAE_K": round(
            float(mean_absolute_error(actual, pred)), 2
        ),
        "RMSE_K": round(
            float(np.sqrt(mean_squared_error(actual, pred))), 2
        ),
        "R2": round(
            float(r2_score(actual, pred)), 4
        ),
    }

    return result, pred


def summarize_tg(values):
    s = pd.Series(values)
    return {
        "n": int(s.size),
        "mean_K": round(float(s.mean()), 2),
        "std_K": round(float(s.std()), 2),
        "min_K": round(float(s.min()), 2),
        "q25_K": round(float(s.quantile(0.25)), 2),
        "median_K": round(float(s.median()), 2),
        "q75_K": round(float(s.quantile(0.75)), 2),
        "max_K": round(float(s.max()), 2),
    }


def main():

    df, X, y = load_data()

    positions = np.arange(len(df))

    # ---------------------------------
    # 实验 A：复现原来的随机划分
    # ---------------------------------

    random_train, random_test = train_test_split(
        positions,
        test_size=TEST_SIZE,
        random_state=SEED,
    )

    random_metrics, _ = evaluate(
        X, y, random_train, random_test
    )

    # ---------------------------------
    # 实验 B：结构描述符聚类
    # ---------------------------------

    # 聚类只使用结构描述符，不使用 Tg
    X_cluster = SimpleImputer(
        strategy="median"
    ).fit_transform(X)

    X_cluster = RobustScaler().fit_transform(
        X_cluster
    )

    clusterer = KMeans(
        n_clusters=N_CLUSTERS,
        n_init=10,
        random_state=SEED,
    )

    groups = clusterer.fit_predict(X_cluster)

    cluster_sizes = pd.Series(groups).value_counts()

    print("\n聚类数量:", len(cluster_sizes))
    print("最小簇样本数:", int(cluster_sizes.min()))
    print("中位簇样本数:", float(cluster_sizes.median()))
    print("最大簇样本数:", int(cluster_sizes.max()))

    # ---------------------------------
    # GroupShuffleSplit
    # 从100次候选划分中选测试样本比例
    # 最接近20%的一次，不参考模型指标或标签
    # ---------------------------------

    splitter = GroupShuffleSplit(
        n_splits=100,
        test_size=TEST_SIZE,
        random_state=SEED,
    )

    best_split = None
    best_gap = float("inf")

    for train_idx, test_idx in splitter.split(
        X, groups=groups
    ):
        gap = abs(
            len(test_idx) / len(df) - TEST_SIZE
        )

        if gap < best_gap:
            best_gap = gap
            best_split = (train_idx, test_idx)

    cluster_train, cluster_test = best_split

    tg_train = y.iloc[cluster_train]
    tg_test = y.iloc[cluster_test]
    ks = ks_2samp(tg_train, tg_test)
    print("\n========== Tg分布检查 ==========")
    print("训练集:", summarize_tg(tg_train))
    print("测试集:", summarize_tg(tg_test))
    print("KS statistic:", round(float(ks.statistic), 4))
    print("KS p-value:", float(ks.pvalue))

    train_groups = set(groups[cluster_train])
    test_groups = set(groups[cluster_test])

    assert train_groups.isdisjoint(test_groups), (
        "错误：训练集和测试集存在相同结构簇！"
    )

    # 检查随机划分中的结构簇重叠
    random_train_groups = set(groups[random_train])
    random_test_groups = set(groups[random_test])

    shared_groups = (
        random_train_groups & random_test_groups
    )

    seen_cluster_ratio = np.isin(
        groups[random_test],
        list(random_train_groups)
    ).mean()

    # ---------------------------------
    # 两种划分使用同一个模型
    # ---------------------------------

    cluster_metrics, cluster_pred = evaluate(
        X, y, cluster_train, cluster_test
    )

    # ---------------------------------
    # 输出比较结果
    # ---------------------------------

    delta = {
        key: round(
            cluster_metrics[key] - random_metrics[key], 4
        )
        for key in random_metrics
    }

    report = {
        "method": "KMeans descriptor clustering + GroupShuffleSplit",
        "seed": SEED,
        "requested_clusters": N_CLUSTERS,
        "actual_clusters": len(cluster_sizes),

        "random_split": {
            "train_rows": len(random_train),
            "test_rows": len(random_test),
            "shared_clusters": len(shared_groups),
            "test_clusters": len(random_test_groups),
            "test_rows_in_train_seen_clusters_pct": round(
                float(seen_cluster_ratio * 100), 2
            ),
            "metrics": random_metrics,
        },

        "cluster_split": {
            "train_rows": len(cluster_train),
            "test_rows": len(cluster_test),
            "train_clusters": len(train_groups),
            "test_clusters": len(test_groups),
            "shared_clusters": len(train_groups & test_groups),
            "Tg_KS": {"statistic": float(ks.statistic), "p_value": float(ks.pvalue)},
            "test_ratio": round(
                len(cluster_test) / len(df), 4
            ),
            "train_Tg_median_K": round(
                float(y.iloc[cluster_train].median()), 2
            ),
            "test_Tg_median_K": round(
                float(y.iloc[cluster_test].median()), 2
            ),
            "metrics": cluster_metrics,
        },

        "delta_cluster_minus_random": delta,
    }

    print("\n========== 实验结果 ==========")
    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ))

    # 保存实际测试集预测
    predictions = df.iloc[cluster_test][
        ["PSMILES", LABEL]
    ].copy()

    predictions["cluster_id"] = groups[cluster_test]
    predictions["predicted_Tg_K"] = cluster_pred
    predictions["error_K"] = (
        predictions["predicted_Tg_K"] - predictions[LABEL]
    )
    predictions["absolute_error_K"] = (
        predictions["error_K"].abs()
    )

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    with open(
        results_dir / "cluster_split_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    predictions.to_csv(
        results_dir / "cluster_split_predictions.csv",
        index=False,
    )

    print("\n结果已保存：")
    print("results/cluster_split_metrics.json")
    print("results/cluster_split_predictions.csv")


if __name__ == "__main__":
    main()
