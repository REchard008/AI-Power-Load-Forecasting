r"""
train.py —— 阶段 2（四）：主流程（训练 → 预测 → 评价 → 出图）

完整流程：
  1. 读取小时级数据
  2. 构造特征与标签（防泄漏设计见 features.py 的说明）
  3. 按时间先后切分训练集 / 测试集
  4. 依次训练 4 个模型（2 个基线 + 2 个机器学习模型）
  5. 在测试集上计算 MAE / RMSE / MAPE / R²
  6. 保存指标表、预测结果，并画出对比曲线

运行方式（在项目根目录下）：
    .\.venv\Scripts\python.exe src\train.py

输出：
    outputs\metrics.csv        各模型指标对比
    outputs\predictions.csv    测试集逐小时的真实值与各模型预测值
    outputs\prediction.png     预测曲线对比图
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

try:
    from plot_style import plt, setup_chinese_font
except ImportError:  # 以模块方式从项目根目录导入时
    from src.plot_style import plt, setup_chinese_font

try:
    from features import TARGET, build_forecast_dataset, split_by_time
    from io_utils import CHINA_HOMES, read_household
    from models import (
        build_linear_regression,
        build_persistence,
        build_random_forest,
        build_seasonal_naive,
        model_display_name,
    )
    from evaluation import compute_metrics, print_metrics
except ImportError:
    from src.features import TARGET, build_forecast_dataset, split_by_time
    from src.io_utils import CHINA_HOMES, read_household
    from src.models import (
        build_linear_regression,
        build_persistence,
        build_random_forest,
        build_seasonal_naive,
        model_display_name,
    )
    from src.evaluation import compute_metrics, print_metrics

# ---------------------------------------------------------------- 路径设置
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PRED_PNG = OUTPUT_DIR / "prediction.png"

# 测试集占最后 20% 的时间段
TRAIN_RATIO = 0.8
HORIZON = 1  # 提前 1 小时预测


def load_hourly(household="UCI") -> pd.DataFrame:
    return read_household(household)


def describe_dataset(ds, X_train, X_test) -> None:
    """打印数据集与切分信息，方便核对「有没有用未来数据」。"""
    print("=" * 72)
    print("数据集信息")
    print("=" * 72)
    print(f"预测目标          : {TARGET}（有功功率，单位 kW）")
    print(f"预测步长          : 提前 {ds.horizon} 小时")
    print(f"总样本数          : {len(ds.X):,} 条（已删除含缺失值的行）")
    print(f"特征数量          : {len(ds.feature_cols)} 个")

    # 时间边界要 +1 小时：特征行的时间是 t，标签其实是 t+1 时刻的值
    tr0 = X_train.index.min() + pd.Timedelta(hours=ds.horizon)
    tr1 = X_train.index.max() + pd.Timedelta(hours=ds.horizon)
    te0 = X_test.index.min() + pd.Timedelta(hours=ds.horizon)
    te1 = X_test.index.max() + pd.Timedelta(hours=ds.horizon)
    print(f"训练集            : {len(X_train):,} 条，预测时段 {tr0:%Y-%m-%d %H:%M} → {tr1:%Y-%m-%d %H:%M}")
    print(f"测试集            : {len(X_test):,} 条，预测时段 {te0:%Y-%m-%d %H:%M} → {te1:%Y-%m-%d %H:%M}")
    print(f"切分方式          : 按时间顺序前 {TRAIN_RATIO:.0%} 训练 / 后 {1 - TRAIN_RATIO:.0%} 测试（未打乱）")
    print()
    print("特征列表：")
    for i in range(0, len(ds.feature_cols), 4):
        print("  " + "  ".join(f"{c:<16}" for c in ds.feature_cols[i:i + 4]))
    print("=" * 72)


def plot_predictions(y_test: pd.Series, preds: dict, path: Path = PRED_PNG) -> None:
    """画两张图：测试集全段对比 + 最后两周放大对比。

    注意：测试集里删掉了一部分行（含缺失值的行、以及每段缺口后 168 小时），
    如果直接画，matplotlib 会把断点前后连成一条斜直线，看起来像"数据突然
    爬升"，会误导读者。所以这里先 reindex 到完整小时索引，让断点处自然留白。
    """
    setup_chinese_font()

    full_index = pd.date_range(y_test.index.min(), y_test.index.max(), freq="h")
    y_full = y_test.reindex(full_index)
    preds_full = {k: pd.Series(v, index=y_test.index).reindex(full_index) for k, v in preds.items()}

    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), dpi=120)

    rf_key = next(k for k in preds_full if "随机森林" in k)

    # 上图：整个测试集（约 10 个月），看整体趋势
    axes[0].plot(y_full.index, y_full.values, linewidth=0.7, color="#333333", label="真实值")
    axes[0].plot(y_full.index, preds_full[rf_key].values, linewidth=0.7, color="#d62728", alpha=0.85, label="随机森林预测")
    axes[0].set_title(f"测试集整体对比（提前 {HORIZON} 小时预测，有效样本 {len(y_test):,} 小时）")
    axes[0].set_ylabel("功率 (kW)")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    # 下图：最后 14 天，看清日周期和四个模型的差别
    zoom_days = 14
    start = y_full.index.max() - pd.Timedelta(days=zoom_days)
    mask = y_full.index >= start

    axes[1].plot(y_full.index[mask], y_full.values[mask], color="#333333", linewidth=2.0, label="真实值")
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    for (name, p), c in zip(preds_full.items(), colors):
        axes[1].plot(p.index[mask], p.values[mask], linewidth=1.1, alpha=0.9, label=name, color=c)
    axes[1].set_title(f"最后 {zoom_days} 天放大对比（4 个模型）")
    axes[1].set_xlabel("时间")
    axes[1].set_ylabel("功率 (kW)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"预测对比图已保存: {path}")


def main(household="UCI") -> None:
    print(f"数据来源：{household}，正在读取小时级数据...")
    df = load_hourly(household)
    output_dir = OUTPUT_DIR if household == "UCI" else OUTPUT_DIR / household

    print("正在构造特征...")
    # 这套特征组合来自 src/experiment.py 的验证集实验（详见 README「精度优化」一节）
    ds = build_forecast_dataset(df, horizon=HORIZON)
    X_train, X_test, y_train, y_test = split_by_time(ds, train_ratio=TRAIN_RATIO)
    describe_dataset(ds, X_train, X_test)
    y_test = ds.at_target_time(y_test)

    print("\n" + "=" * 72)
    print("模型训练与预测")
    print("=" * 72)

    # 随机森林用的是验证集上选出的参数（300 棵、叶节点至少 2 个样本）
    models = [
        build_persistence(),
        build_seasonal_naive(HORIZON),
        build_linear_regression(),
        build_random_forest(n_estimators=300, min_samples_leaf=2),
    ]
    results: dict[str, dict] = {}
    preds: dict[str, "pd.Series"] = {}

    for model in models:
        name = model_display_name(model)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        elapsed = time.perf_counter() - t0

        preds[name] = pd.Series(y_pred, index=y_test.index)
        results[name] = compute_metrics(y_test.to_numpy(), y_pred)
        print(f"  [OK] {name:<34} 用时 {elapsed:6.2f} 秒")

    print("\n" + "=" * 72)
    print("测试集评价结果（指标越小越好，R² 越大越好）")
    print("=" * 72)
    frame = print_metrics(results)

    # 随机森林相对持久化基线的提升幅度——这是"模型到底有没有用"的关键证据
    base_key = next(k for k in results if "持久化" in k)
    rf_key = next(k for k in results if "随机森林" in k)
    base_mae = results[base_key]["MAE_kw"]
    rf_mae = results[rf_key]["MAE_kw"]
    change = f"{(rf_mae / base_mae - 1):+.1%}" if base_mae else "基线误差为零，无法计算相对变化"
    print(f"随机森林相对持久化基线的 MAE 变化 {change}（{base_mae:.4f} → {rf_mae:.4f} kW）")

    # 随机森林给出特征重要性，能解释"模型靠什么在预测"
    rf_model = models[3]
    imp = pd.Series(rf_model.feature_importances_, index=ds.feature_cols).sort_values(ascending=False)
    print("\n随机森林特征重要性（前 8）：")
    for name, v in imp.head(8).items():
        print(f"  {name:<16} {v * 100:5.1f}%")

    # ---------------------------------------------------------------- 保存
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")

    out = pd.DataFrame({"真实值": y_test})
    for name, p in preds.items():
        out[name] = p
    out.index.name = "预测时刻"
    out.to_csv(output_dir / "predictions.csv", encoding="utf-8-sig")
    print(f"指标表和预测结果已保存到 {output_dir}")

    plot_predictions(y_test, preds, output_dir / "prediction.png")
    print("\n阶段 2 完成。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在指定住户的历史记录上评估四个模型")
    parser.add_argument("--household", choices=("UCI", *CHINA_HOMES), default="UCI")
    main(parser.parse_args().household)
