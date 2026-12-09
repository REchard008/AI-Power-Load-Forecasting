r"""
evaluation.py —— 阶段 2（二）：评价指标

为什么不能只看一个指标？

  MAE（平均绝对误差）  : 与负荷同单位（kW），最直观——"平均差了多少千瓦"。
  RMSE（均方根误差）   : 对大误差更敏感（先平方再开方），能暴露"偶尔差很远"的模型。
  MAPE（平均绝对百分比误差）: 相对误差，便于跨数据量级比较，但对接近 0 的值会爆炸。
  R²（决定系数）       : 解释了多少方差，1.0 最好，0 等于"只会预测平均值"。

【MAPE 的局限，必须写在文档里】
本数据中负荷最低 0.124 kW（不是 0，所以可以用），但当真实值很小时，
分母小会让 MAPE 异常放大（例如真实 0.13、预测 0.30，单点误差就超过 200%）。
所以本实现会：
  1. 只在 |真实值| > 阈值 的样本上计算 MAPE；
  2. 同时报告参与计算的样本比例，避免"悄悄丢掉难算的样本"。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 计算 MAPE 时忽略分母过小的样本（单位：kW）
MAPE_EPS = 0.05


def compute_metrics(y_true, y_pred) -> dict:
    """计算一组预测的指标，返回字典。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"长度不一致: y_true={y_true.shape}, y_pred={y_pred.shape}")
    if np.isnan(y_pred).any():
        raise ValueError("预测结果里含 NaN，请检查模型或特征")

    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)

    mask = np.abs(y_true) > MAPE_EPS
    if mask.sum() == 0:
        mape, mape_ratio = float("nan"), 0.0
    else:
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
        mape_ratio = float(mask.sum() / len(y_true))

    return {
        "MAE_kw": mae,
        "RMSE_kw": rmse,
        "MAPE_pct": mape,
        "R2": r2,
        "n_samples": int(len(y_true)),
        "MAPE_样本占比": mape_ratio,
    }


def metrics_to_frame(results: dict[str, dict]) -> pd.DataFrame:
    """把 {模型名: 指标字典} 转成便于打印/保存的表格。"""
    rows = []
    for name, m in results.items():
        rows.append(
            {
                "模型": name,
                "MAE (kW)": round(m["MAE_kw"], 4),
                "RMSE (kW)": round(m["RMSE_kw"], 4),
                "MAPE (%)": round(m["MAPE_pct"], 2) if not np.isnan(m["MAPE_pct"]) else float("nan"),
                "R²": round(m["R2"], 4),
                "样本数": m["n_samples"],
            }
        )
    return pd.DataFrame(rows)


def print_metrics(results: dict[str, dict]) -> pd.DataFrame:
    """在终端打印一份对齐的指标对比表，并返回透视表。"""
    frame = metrics_to_frame(results)
    with pd.option_context("display.unicode.east_asian_width", True, "display.width", 200):
        print(frame.to_string(index=False))
    return frame
