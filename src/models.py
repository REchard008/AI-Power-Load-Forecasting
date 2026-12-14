r"""
models.py —— 阶段 2（三）：基线模型与机器学习模型

为什么一定要有「基线」？

  如果只报告「随机森林 MAE = 0.15 kW」，这个数字是好是坏没人知道。
  基线给出一个最低标准：
      - 持久化基线：假设"下一小时和这一小时一样"
      - 季节朴素基线：假设"下一小时和昨天同一时刻一样"
  机器学习模型的精度必须明显优于基线，才说明它真的学到了东西，
  否则就只是把简单规则包了一层。

所有模型都实现同样的接口（fit / predict），这样主流程里可以统一循环，
不用为每个模型写一段重复代码。
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression


class LagBaseline:
    """用某一列滞后特征直接当预测值的基线模型（不需要训练）。

    参数
    ----
    column : 用哪一列作为预测值
             "lag_1"  -> 持久化基线（下一小时 ≈ 当前小时）
             "lag_24" -> 季节朴素基线（下一小时 ≈ 昨天同一时刻）
    name   : 显示名称
    """

    def __init__(self, column: str, name: str):
        self.column = column
        self.name = name

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LagBaseline":
        # 基线不需要训练，但保留 fit 是为了和其它模型接口一致
        return self

    def predict(self, X: pd.DataFrame):
        return X[self.column].to_numpy(dtype=float)


def build_persistence() -> LagBaseline:
    """持久化基线：ŷ(t+1) = y(t)，即直接用当前小时的值。"""
    return LagBaseline(column="lag_1", name="基线①持久化（下一小时≈当前）")


def build_seasonal_naive(horizon: int = 1) -> LagBaseline:
    """目标前一天为 t+horizon-24，lag_1 对应当前时刻 t。"""
    if not 1 <= horizon <= 24:
        raise ValueError("昨日同刻基线支持提前 1 至 24 小时。")
    return LagBaseline(column=f"lag_{25 - horizon}", name="基线②季节朴素（≈昨天同一时刻）")


def build_linear_regression() -> LinearRegression:
    """线性回归：最简单、最可解释的机器学习模型，作为对照。"""
    return LinearRegression()


def build_random_forest(
    n_estimators: int = 200,
    random_state: int = 42,
    min_samples_leaf: int = 1,
) -> RandomForestRegressor:
    """随机森林：本项目的主力模型。

    为什么选它？
      - 不需要特征标准化
      - 能自动捕捉非线性和特征交互（例如"周末 + 晚上"的组合效应）
      - 训练快、不易过拟合，适合几千到几万行的表格数据
      - 对初学者友好：没有学习率、迭代轮数这些难调的超参数

    n_jobs=-1 表示用上所有 CPU 核心（本机多核，能明显加速）。
    random_state 固定随机种子，保证每次运行结果一致、可复现。
    min_samples_leaf 限制叶节点最少样本数，适当加大可以抑制过拟合、
    让模型不那么"死记"训练集里的噪声（但对本数据通常是 1 就够）。
    """
    return RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        min_samples_leaf=min_samples_leaf,
        n_jobs=-1,
    )


def build_hist_gradient_boosting(
    max_iter: int = 300,
    learning_rate: float = 0.06,
    max_leaf_nodes: int = 31,
    random_state: int = 42,
) -> HistGradientBoostingRegressor:
    """梯度提升树（sklearn 的 Hist 版本），作为随机森林的更强对照。

    和随机森林的区别（一句话）：
      随机森林 = 很多棵树"各学各的"，然后投票平均；
      梯度提升 = 一棵接一棵地学"上一棵还没学好的部分"（残差），逐步逼近。
    它在表格数据上通常比随机森林更准，代价是训练稍慢、更容易调参过度。

    max_iter 控制树的数量，learning_rate 控制每棵树的影响力度，两者要配合。
    """
    return HistGradientBoostingRegressor(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        random_state=random_state,
    )


def build_all_models() -> list:
    """按「从简单到复杂」的顺序返回所有待比较的模型。"""
    return [
        build_persistence(),
        build_seasonal_naive(),
        build_linear_regression(),
        build_random_forest(),
    ]


def model_display_name(model) -> str:
    """给每个模型一个中文名，用于打印和图表图例。"""
    if isinstance(model, LagBaseline):
        return model.name
    if isinstance(model, LinearRegression):
        return "模型①线性回归"
    if isinstance(model, RandomForestRegressor):
        return f"模型②随机森林（{model.n_estimators} 棵树）"
    if isinstance(model, HistGradientBoostingRegressor):
        return f"模型③梯度提升（{model.max_iter} 轮）"
    return type(model).__name__
