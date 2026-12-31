# 聚合物玻璃化转变温度预测

**只用重复单元结构，遇到训练时没见过的结构簇，Tg 能预测多准？** 在 PolyMetriX 的 7,367 条记录上，项目默认 LightGBM 的结构簇五折平均绝对误差（MAE）为 **34.09 ± 1.60 K**，平均 **R² 为 0.8099**。单条材料的误差可能大得多，例如聚二甲基硅氧烷（PDMS）被高估了 **174.71 K**。

随机划分给出了更乐观的结果。固定同一个 HistGradientBoosting（HGB）模型，随机五折的 MAE 是 **25.92 K**，按结构簇留出后是 **34.78 K**。换一种出题方式，影响比在同一套题上更换模型大得多。

[随机基线](reports/一页报告.md) · [SHAP 与材料物理](reports/Step4_SHAP.md) · [误差与加权实验](reports/Step5_errors.md) · [四行简历与五个面试追问](reports/面试与简历.md)

## 数据和问题边界

玻璃化转变与聚合物链段的协同运动有关。本项目用主链、侧链和完整重复单元的 **100 个预计算结构描述符**预测实验 Tg 标签，单位为 K。数据来自 Sreekanth Kunchapu 和 Kevin Maik Jablonka 发布的 [Curated Glass Transition Temperature for Polymers, v1](https://doi.org/10.5281/zenodo.14980914)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。上游的多源整理和中位数汇总方法见 [PolyMetriX 论文](https://www.nature.com/articles/s41524-025-01823-y)。这里新增了分组、预测与误差分析。

- **质检**　按标签非空、PSMILES 去重、0 < Tg ≤ 1,000 K 的顺序检查。三项均剔除 0 条，描述符缺失 0 格。Tg 中位数为 410.1 K。原始文件 SHA-256 和各项计数见 [metrics.json](results/metrics.json)。
- **标签隔离**　只选列名含 `.features.` 的字段。排除 `meta.*`，包括 Tg 列表、范围、标准差、可靠性、测量数和来源。每折的模型流水线只在训练集拟合中位数填补和常量过滤，默认 LightGBM 五折均保留 99 列。
- **相同输入也可能有不同标签**　7,367 个不同的 PSMILES 只有 7,366 种描述符向量。清洗后行号 1789、1807（从 0 开始）的 100 个数完全相同，实验标签却分别为 400.15 和 350.00 K。两条记录都保留在簇 35，第 5 折同时留出，默认模型对两者都预测 345.77 K。[逐行核对](results/weighted_oof_predictions.csv)

## 泛化验证

随机划分像从同一套题库里抽练习题。结构簇分组则将一整类题留到考试再看。先对**全体 X** 做中位数填补和 RobustScaler 缩放，再用 KMeans（50 簇，`n_init=10`，`random_state=42`）生成分组。这个过程不使用 Tg，但看过留出样本的特征分布。**这是描述符聚类分组，不能宣称严格的化学骨架划分或外部验证。**

| 单次留出 | 训练 / 测试条数 | MAE / K | RMSE / K | R² |
|---|---:|---:|---:|---:|
| 随机 · 训练集均值 | 5,893 / 1,474 | 94.99 | 112.62 | −0.0022 |
| 随机 · 随机森林 | 5,893 / 1,474 | 27.48 | 40.23 | 0.8721 |
| 随机 · HGB | 5,893 / 1,474 | 26.21 | 38.66 | 0.8819 |
| 结构簇留出 · HGB | 5,881 / 1,486 | 35.73 | 47.44 | 0.7800 |

随机测试样本 **100%** 来自训练中出现过的簇。GroupShuffleSplit 从 100 个候选中只按测试样本占比最接近 20% 选取，训练 40 簇、测试 10 簇，交集为 0。两组 Tg 的 KS 统计量为 **0.0894**，即两条累计分布曲线最大相差约 8.94 个百分点。存在轻微偏移，无法把全部误差差距都归因于结构差异。[随机基线](results/metrics.json) · [分组与 KS](results/cluster_split_metrics.json)

| HGB 五折对照 | MAE / K | 平均 R² ± 标准差 | 合并折外 R² |
|---|---:|---:|---:|
| 随机 KFold | 25.92 ± 0.90 | 0.8878 ± 0.0110 | 0.8880 |
| 结构簇 GroupKFold | 34.78 ± 1.68 | 0.8034 ± 0.0409 | 0.8244 |

随机第 1 折和单次随机测试集使用同一种子，样本及预测重合，不能当作第二次独立验证。分组五折每折的训练、验证簇交集都为 0。每条记录只在没见过它的模型上预测一次，得到折外预测（OOF）。表中 ± 是五折样本标准差。平均 R² 逐折计算，合并折外 R² 则对所有折外预测一次计算，二者参照的标签均值不同。[五折明细](results/cv_metrics.json) · [折外预测](results/cv_predictions.csv)

## 相同分组下比较模型

| 模型或对照 | 五折 MAE / K | 五折 RMSE / K | 合并折外 R² |
|---|---:|---:|---:|
| HGB | 34.78 ± 1.68 | 47.15 ± 3.00 | 0.8244 |
| XGBoost（原始存档） | 34.65 ± 2.08 | 46.98 ± 3.78 | 0.8253 |
| **LightGBM（项目默认）** | **34.09 ± 1.60** | 46.29 ± 2.92 | 0.8307 |
| LightGBM（嵌套调参） | 34.26 ± 1.59 | 46.24 ± 2.86 | 0.8311 |
| LightGBM（两端加权） | 34.35 ± 1.77 | 46.64 ± 3.03 | 0.8281 |

**按 MAE 保留项目默认版**，即 600 棵树、学习率 0.05、每棵树最多 31 个叶子，其他参数见 [make_lgbm](src/tune_lightgbm.py)。外层五折评估、内层四折从 12 组参数中选择。调参版 RMSE 略低，MAE 却高了约 0.17 K。在全数据上搜索得到的最低 MAE 为 33.95 K。由于这批折已参与选参，该分数不能代替外层成绩。模型差距小，未检验统计显著性。[三模型结果](results/model_comparison.json) · [嵌套验证](results/lightgbm_tuning.json) · [加权实验](results/error_analysis.json)

**复现差异**　表中保留原始记录。本次 Windows 复跑时，XGBoost 的 MAE 为 34.29 ± 1.82 K，随机森林 MAE 仍为 27.48 K，RMSE 为 40.22 K，R² 为 0.8722。只改本机 OpenMP 线程数就能改变 XGBoost 的预测，历史环境信息不足以确定全部原因。HGB 和默认 LightGBM 的分组预测与原存档逐条吻合。参见[本次复核记录与软件版本](results/reproduction_check.json)。

## 模型依据和失准案例

对每折留出的样本使用 LightGBM 原生 TreeSHAP。像拆账单一样，将该折基准值和各项贡献相加，逐条还原预测。下图左侧看贡献大小，右侧看预测被推高还是拉低。颜色表示每项特征在样本中的相对高低。

![7,367 条折外预测的全局 SHAP，重复单元总环数与可旋转键数排在前两位](reports/shap_global.png)

- **符合直觉的部分**　单元总环数和可旋转键数的平均绝对贡献分别是 38.60 和 24.01 K。环多时预测通常更高，可旋转键多时通常更低，符合链段运动受限程度的直觉。这些数值不能当作增加一个环或一根键的因果效应。
- **需要谨慎的部分**　芳香环数仅排第 49，但与总环数的秩相关为 0.951，相关特征会分担贡献。氢键供体与受体的贡献方向不同，基团计数也无法给出实际氢键强度。
- **两个折外案例**　无规聚苯乙烯（PS）的预测为 370.51 K，标签 369.11 K。PDMS 的预测为 323.71 K，标签 149.00 K。短单元里的可旋转键数难以表示 Si–O 主链的转动势垒。PDMS 单元只有两个碳，但上游 `sp3_carbon_count` 为 4，解释这一列时也要谨慎。

[两例拆解图](reports/shap_cases.png) · [材料物理分析和上游字段核查](reports/Step4_SHAP.md) · [全量排名](results/shap_importance.csv) · [逐折加和检验](results/shap_summary.json)

## 大误差和一次改进尝试

默认 LightGBM 的折外绝对误差第 90 百分位为 **72.30 K**。达到该门槛的 737 条记录贡献了 30.74% 的总绝对误差。簇 34 有 65 / 292 条达到门槛。GREA 占全体记录的 97.33%，小来源各自的误差率容易受少数样本影响。

将训练折中 Tg < 300 K 或 Tg ≥ 600 K 的相对权重设为 2，其余为 1，每折归一到平均权重 1。低温端 MAE 降低 2.14 K，高温端降低 2.44 K，但中间温区增加 0.87 K。使用同一误差门槛，102 条退出、130 条新进入，大误差净增 28 条。假设来自已查看的折外结果，这次对照属于探索性验证。

![默认版预测偏差，以及两端加权对各温区 MAE 的影响](reports/error_by_tg.png)

[按温区、结构簇和来源分析](reports/Step5_errors.md) · [全部 50 簇](results/error_by_cluster.csv) · [配对预测](results/weighted_oof_predictions.csv)

## 局限与下一次验证

重复单元质量描述符无法反映实际样品的链分子量、分散度和端基。热历史、测量条件与来源也可能影响标签。同一组折被用于比较多个方案，当前还没有独立外部测试集。若要用于材料筛选，应先指定可接受误差，再用来源独立、分子量和测试条件明确的材料验证，尤其关注硅氧烷和高 Tg 样本。

## 复现

在 Windows PowerShell 中运行。测试环境为 Python 3.12.14。首次运行自动从 Zenodo 下载 CSV 到 `data/`。脚本会覆盖同名结果，建议在新克隆中执行。原始数据和虚拟环境均由 Git 忽略。

```powershell
git clone --branch main https://github.com/zhetengai/polymer-tg-prediction.git
Set-Location polymer-tg-prediction
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:OMP_NUM_THREADS = "4"
$env:LOKY_MAX_CPU_COUNT = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $py src/run_pipeline.py
& $py src/validate_cluster_split.py
& $py src/cv_validation.py
& $py src/compare_boosting.py
& $py src/tune_lightgbm.py
& $py src/explain_lightgbm.py
& $py src/analyze_errors.py
```

已有仓库随附的 `results/metrics.json`、`results/lightgbm_tuning.json` 和 `results/nested_cv_predictions.csv` 时，只复现 Step 4、5 可以在安装依赖并设置线程后直接运行最后两条命令。macOS / Linux 在虚拟环境中用 `python src/脚本名.py` 按相同顺序运行。跨平台和不同依赖版本可能改变分组或模型结果。若默认预测无法与存档对齐，解释脚本会停止，避免将另一套模型的解释套到旧预测上。
