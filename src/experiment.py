r"""
experiment.py —— 阶段 2.5：精度优化实验（严格遵守验证集协议）

【为什么不能"反复试参数看测试集"】

测试集的作用是"最终考试"。如果你试了 10 组特征，每次都看测试集分数、
挑最高的那组，那么测试集实际上已经参与了模型选择——你等于在考场上
一边做题一边对答案。这叫「测试集调参」，是一种隐蔽的过拟合，
最后的分数会偏乐观，而且在真实场景里根本复现不了。

【本脚本的做法】

    训练集 70%  ──►  验证集 10%  ──►  测试集 20%
    用来拟合参数      用来挑选配置      只评估一次

  1. 所有特征组合、模型、超参数的选择，只在「验证集」上比较；
  2. 选出验证集上最好的配置后，用「训练集 + 验证集」重新训练；
  3. 最后在测试集上评估一次，作为最终成绩。

运行方式：
    .\.venv\Scripts\python.exe src\experiment.py

输出：
    outputs\validation_results.csv   各配置在验证集上的成绩（用于选择）
    outputs\final_test_results.csv   最终配置在测试集上的成绩（只跑一次）
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

try:
    from features import (
        LAGS,
        LAGS_EXTENDED,
        ROLL_WINDOWS,
        ROLL_WINDOWS_EXTENDED,
        SUB_METERING,
        TARGET,
        build_dataset,
    )
    from models import (
        build_hist_gradient_boosting,
        build_linear_regression,
        build_persistence,
        build_random_forest,
        model_display_name,
    )
    from evaluation import compute_metrics
except ImportError:
    from src.features import (
        LAGS,
        LAGS_EXTENDED,
        ROLL_WINDOWS,
        ROLL_WINDOWS_EXTENDED,
        SUB_METERING,
        TARGET,
        build_dataset,
    )
    from src.models import (
        build_hist_gradient_boosting,
        build_linear_regression,
        build_persistence,
        build_random_forest,
        model_display_name,
    )
    from src.evaluation import compute_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HOURLY_CSV = PROJECT_ROOT / "data" / "processed" / "hourly_load.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.1      # 训练 70% / 验证 10% / 测试 20%


def build_configs() -> list[dict]:
    """要比较的所有配置（特征组合 × 模型）。

    每一步只改动一个因素，这样"精度为什么变化"才能说清楚。
    """
    return [
        {
            "名称": "A. 基础特征 + 随机森林200",
            "lags": LAGS, "roll": ROLL_WINDOWS, "diff": False, "extra": (),
            "factory": lambda: build_random_forest(200),
        },
        {
            "名称": "B. 扩展滞后 + 随机森林200",
            "lags": LAGS_EXTENDED, "roll": ROLL_WINDOWS, "diff": False, "extra": (),
            "factory": lambda: build_random_forest(200),
        },
        {
            "名称": "C. 扩展滞后+短窗口 + 随机森林200",
            "lags": LAGS_EXTENDED, "roll": ROLL_WINDOWS_EXTENDED, "diff": False, "extra": (),
            "factory": lambda: build_random_forest(200),
        },
        {
            "名称": "D. 扩展滞后+短窗口+变化量 + 随机森林200",
            "lags": LAGS_EXTENDED, "roll": ROLL_WINDOWS_EXTENDED, "diff": True, "extra": (),
            "factory": lambda: build_random_forest(200),
        },
        {
            "名称": "E. 同 D + 随机森林300(叶节点≥2)",
            "lags": LAGS_EXTENDED, "roll": ROLL_WINDOWS_EXTENDED, "diff": True, "extra": (),
            "factory": lambda: build_random_forest(300, min_samples_leaf=2),
        },
        {
            "名称": "F. 同 D + 梯度提升(300轮/0.06)",
            "lags": LAGS_EXTENDED, "roll": ROLL_WINDOWS_EXTENDED, "diff": True, "extra": (),
            "factory": lambda: build_hist_gradient_boosting(300, 0.06),
        },
        {
            "名称": "G. 同 D + 梯度提升(600轮/0.03)",
            "lags": LAGS_EXTENDED, "roll": ROLL_WINDOWS_EXTENDED, "diff": True, "extra": (),
            "factory": lambda: build_hist_gradient_boosting(600, 0.03),
        },
        {
            "名称": "H. 同 D + 线性回归",
            "lags": LAGS_EXTENDED, "roll": ROLL_WINDOWS_EXTENDED, "diff": True, "extra": (),
            "factory": build_linear_regression,
        },
        {
            "名称": "I. 同 E + 分表计量特征",
            "lags": LAGS_EXTENDED, "roll": ROLL_WINDOWS_EXTENDED, "diff": True,
            "extra": SUB_METERING,
            "factory": lambda: build_random_forest(300, min_samples_leaf=2),
        },
        {
            "名称": "J. 同 I + 电压/电流特征（对照）",
            "lags": LAGS_EXTENDED, "roll": ROLL_WINDOWS_EXTENDED, "diff": True,
            "extra": SUB_METERING + ("voltage_v", "intensity_a"),
            "factory": lambda: build_random_forest(300, min_samples_leaf=2),
        },
    ]


def split_three_way(n: int) -> tuple[slice, slice, slice]:
    """按时间顺序切出 训练 / 验证 / 测试 三段（用位置切片，绝不打乱）。"""
    n_train = int(n * TRAIN_RATIO)
    n_val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
    return slice(0, n_train), slice(n_train, n_val_end), slice(n_val_end, n)


def main() -> None:
    print("正在读取小时级数据...")
    df = pd.read_csv(HOURLY_CSV, index_col="datetime", parse_dates=True)

    rows = []
    print(f"\n{'=' * 78}")
    print(f"第一步：在验证集上比较 {len(build_configs())} 个配置（测试集不参与）")
    print("=" * 78)

    # 先算一个持久化基线作为参照（它不需要训练）
    for cfg in build_configs():
        ds = build_dataset(
            df, target=TARGET, lags=cfg["lags"],
            roll_windows=cfg["roll"], with_diff=cfg["diff"],
            extra_series=cfg["extra"],
        )
        n = len(ds.X)
        s_tr, s_val, s_te = split_three_way(n)

        X_train, y_train = ds.X.iloc[s_tr], ds.y.iloc[s_tr]
        X_val, y_val = ds.X.iloc[s_val], ds.y.iloc[s_val]

        model = cfg["factory"]()
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        pred_val = model.predict(X_val)
        elapsed = time.perf_counter() - t0

        m = compute_metrics(y_val.to_numpy(), pred_val)
        rows.append({
            "配置": cfg["名称"],
            "特征数": len(ds.feature_cols),
            "验证集MAE": round(m["MAE_kw"], 4),
            "验证集RMSE": round(m["RMSE_kw"], 4),
            "验证集R²": round(m["R2"], 4),
            "耗时秒": round(elapsed, 2),
        })
        print(f"  [OK] {cfg['名称']:<40} MAE={m['MAE_kw']:.4f}  R²={m['R2']:.4f}  ({elapsed:.1f}s)")

    # 持久化基线（用扩展特征里的一行算，作为"及格线"）
    ds_ref = build_dataset(df, target=TARGET, lags=LAGS_EXTENDED,
                           roll_windows=ROLL_WINDOWS_EXTENDED, with_diff=True)
    n = len(ds_ref.X)
    s_tr, s_val, s_te = split_three_way(n)
    base = build_persistence()
    base.fit(ds_ref.X.iloc[s_tr], ds_ref.y.iloc[s_tr])
    m_base = compute_metrics(ds_ref.y.iloc[s_val].to_numpy(), base.predict(ds_ref.X.iloc[s_val]))
    print(f"  ·  参照：持久化基线{' ' * 27} MAE={m_base['MAE_kw']:.4f}  R²={m_base['R2']:.4f}")

    result = pd.DataFrame(rows).sort_values("验证集MAE").reset_index(drop=True)
    print(f"\n{'=' * 78}")
    print("验证集排名（MAE 从小到大）")
    print("=" * 78)
    with pd.option_context("display.unicode.east_asian_width", True, "display.width", 200):
        print(result.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_DIR / "validation_results.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- 第二步
    best_name = result.iloc[0]["配置"]
    best_cfg = next(c for c in build_configs() if c["名称"] == best_name)
    print(f"\n{'=' * 78}")
    print(f"第二步：选出验证集最优配置 → {best_name}")
    print("用 训练集+验证集(前80%) 重新训练，最后在测试集(后20%)上评估一次")
    print("=" * 78)

    ds = build_dataset(df, target=TARGET, lags=best_cfg["lags"],
                       roll_windows=best_cfg["roll"], with_diff=best_cfg["diff"],
                       extra_series=best_cfg["extra"])
    n = len(ds.X)
    n_train80 = int(n * 0.8)
    X_fit, y_fit = ds.X.iloc[:n_train80], ds.y.iloc[:n_train80]
    X_test, y_test = ds.X.iloc[n_train80:], ds.y.iloc[n_train80:]

    final_model = best_cfg["factory"]()
    t0 = time.perf_counter()
    final_model.fit(X_fit, y_fit)
    pred_test = final_model.predict(X_test)
    elapsed = time.perf_counter() - t0

    final = compute_metrics(y_test.to_numpy(), pred_test)

    # 同一测试集上再算一次持久化基线，用于对比
    base.fit(X_fit, y_fit)
    base_m = compute_metrics(y_test.to_numpy(), base.predict(X_test))

    print(f"最优配置        : {best_name}")
    print(f"特征数          : {len(ds.feature_cols)}")
    print(f"训练样本        : {len(X_fit):,} 条（2006-12 至 2010-01 附近）")
    print(f"测试样本        : {len(X_test):,} 条（2010-01 之后）")
    print(f"训练耗时        : {elapsed:.2f} 秒")
    print()
    print(f"  最终模型  MAE={final['MAE_kw']:.4f} kW  RMSE={final['RMSE_kw']:.4f} kW  "
          f"MAPE={final['MAPE_pct']:.2f}%  R²={final['R2']:.4f}")
    print(f"  持久化基线 MAE={base_m['MAE_kw']:.4f} kW  RMSE={base_m['RMSE_kw']:.4f} kW  "
          f"MAPE={base_m['MAPE_pct']:.2f}%  R²={base_m['R2']:.4f}")
    print(f"  MAE 相对基线降低 {(base_m['MAE_kw'] - final['MAE_kw']) / base_m['MAE_kw'] * 100:.1f}%")
    print(f"  RMSE 相对基线降低 {(base_m['RMSE_kw'] - final['RMSE_kw']) / base_m['RMSE_kw'] * 100:.1f}%")

    pd.DataFrame([{
        "配置": best_name,
        "MAE_kw": round(final["MAE_kw"], 4),
        "RMSE_kw": round(final["RMSE_kw"], 4),
        "MAPE_pct": round(final["MAPE_pct"], 2),
        "R2": round(final["R2"], 4),
        "测试样本数": final["n_samples"],
    }]).to_csv(OUTPUT_DIR / "final_test_results.csv", index=False, encoding="utf-8-sig")
    print(f"\n结果已保存: {OUTPUT_DIR / 'final_test_results.csv'}")
    print("\n阶段 2.5 完成。")


if __name__ == "__main__":
    main()
