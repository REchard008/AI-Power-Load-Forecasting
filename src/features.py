r"""
features.py —— 阶段 2（一）：时间序列特征工程

【这一节是整个项目最容易出错的地方】

我们要做的任务：
    站在第 t 小时，利用「已经发生」的信息，预测第 t+1 小时的负荷。

命名约定（很重要，请先看懂这一点）：
    lag_k 始终取 t-(k-1) 时刻的值。提前 1 小时时，等价于目标往前推 k 小时。
    因为预测目标是 t+1，所以：
        lag_1   = y(t)      当前小时的值（1 步前）
        lag_2   = y(t-1)    2 小时前
        lag_24  = y(t-23)   昨天同一时刻（对应目标 t+1 的 24 小时前）
        lag_168 = y(t-167)  上周同一时刻

这个约定让两个基线模型可以直接写成：
    持久化基线      -> 直接用 lag_1
    「昨天同一时刻」 -> 直接用 lag_24

【防数据泄漏的三个要点】

1. 目标错位：目标 y 是 shift(-1)（未来），所有特征都是 shift(0) 或 shift(+k)
   （过去/现在）。两者在时间上永远不重叠。

2. 滚动统计：这里用 rolling(24).mean() 是安全的，因为它只统计「过去的 24 条
   到当前为止」，不包含未来。相反，如果写成 shift(-1).rolling(24).mean()，
   就会把未来信息混进来——那是典型的泄漏。

3. 缺失值不插值：原始数据里有 7 段长达 14～119 小时的缺口（真实停电/设备故障）。
   插值 119 小时等于凭空编造数据，会让指标虚高。这里的做法是「保留 NaN，
   最后整行删除」，并在文档里如实说明损失了多少样本。
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# 默认预测目标列（见 data/README.md 的字段说明）
TARGET = "active_power_kw"

# 滞后特征：往回看的步数（1 = 当前小时）
LAGS = (1, 2, 3, 24, 168)

# 滚动统计窗口：24 小时（1 天）、168 小时（1 周）
ROLL_WINDOWS = (24, 168)

# ---- 下面两组是「扩展特征」，用于阶段 2.5 的精度对比实验 ----
# 增加了 4～12 小时的短滞后：负荷在几小时内是有惯性的（开机/关机有过程）
LAGS_EXTENDED = (1, 2, 3, 4, 5, 6, 12, 24, 168)

# 增加了 3/6/12 小时的短窗口：捕捉"最近几小时在爬升还是在回落"
ROLL_WINDOWS_EXTENDED = (3, 6, 12, 24, 168)

# 分表计量列：厨房 / 洗衣房 / 热水器+空调 的用电量
#
# 为什么这三列有用？
#   总有功功率只告诉你"用了多少电"，但不告诉你"是什么在用电"。
#   分表计量能反映"洗碗机/洗衣机/热水器是否在运行"，而电器一旦启动，
#   往往还会持续若干小时，这对预测下一小时是额外的有效信息。
#
# 注意：电压(voltage_v)和电流(intensity_a)虽然也能用，但实测反而让精度下降
# （功率 ≈ 电压 × 电流，信息高度重复，只会给随机森林增加噪声）。
SUB_METERING = ("kitchen_wh", "laundry_wh", "water_heater_ac_wh")


@dataclass
class Dataset:
    """打包特征矩阵、标签、列名和切分点，方便在流程里传递。"""

    X: pd.DataFrame          # 特征矩阵（索引 = 第 t 小时）
    y: pd.Series             # 标签：第 t+horizon 小时的值，仍按 t 索引
    feature_cols: list       # 特征列名顺序（训练/预测必须一致）
    horizon: int             # 预测步长（小时）

    def at_target_time(self, values: pd.Series) -> pd.Series:
        """将观测时刻 t 改为图表、导出需要的目标时刻 t+horizon。"""
        times = values.index + pd.Timedelta(hours=self.horizon)
        return values.set_axis(times.rename("预测时刻"))


def build_dataset(
    df: pd.DataFrame,
    target: str = TARGET,
    horizon: int = 1,
    dropna: bool = True,
    lags: tuple = LAGS,
    roll_windows: tuple = ROLL_WINDOWS,
    with_diff: bool = False,
    extra_series: tuple = (),
) -> Dataset:
    """把「单列负荷序列」变成「监督学习用的 X / y」。

    参数
    ----
    df : 至少包含 target 列、且索引是完整小时级 DatetimeIndex 的 DataFrame
    target : 预测目标的列名
    horizon : 预测提前量（小时）。默认 1，即预测下一小时
    dropna : 是否删除含缺失值的行（默认 True）
    lags : 使用哪些滞后阶数（传 LAGS_EXTENDED 可得到更密的短期滞后）
    roll_windows : 使用哪些滚动窗口
    with_diff : 是否加入「变化量」特征（当前值减去过去某个时刻的值）
    extra_series : 额外加入哪些列的历史特征（传 SUB_METERING 得到分表计量特征）
    """
    if horizon < 1:
        raise ValueError("预测步长至少为 1 小时。")
    s = df[target].astype(float)

    # 索引必须是「连续不间断」的小时序列，否则 shift(k) 就不等于「k 小时前」。
    # 这里做一个断言，防止以后换数据源时悄悄出错。
    expected = pd.date_range(s.index.min(), s.index.max(), freq="h")
    if len(expected) != len(s) or not s.index.equals(expected):
        raise ValueError(
            "输入序列的小时索引不连续（或有重复），"
            "请先用 data_loader.to_hourly() 做 resample 聚合。"
        )

    idx = s.index
    feats = pd.DataFrame(index=idx)

    # ---------- 1) 日历特征：负荷有强烈的「日周期」和「周周期」 ----------
    feats["hour"] = idx.hour
    feats["dayofweek"] = idx.dayofweek        # 0=周一, 6=周日
    feats["month"] = idx.month
    feats["is_weekend"] = (idx.dayofweek >= 5).astype(int)

    # 小时和星期做成「环形」编码。
    # 为什么？23 点和 0 点在时间上只差 1 小时，但直接当数字用是 23 和 0，
    # 线性模型会以为它们离得最远。用 sin/cos 映射到圆上就正确了。
    feats["hour_sin"] = np.sin(2 * np.pi * feats["hour"] / 24)
    feats["hour_cos"] = np.cos(2 * np.pi * feats["hour"] / 24)
    feats["dow_sin"] = np.sin(2 * np.pi * feats["dayofweek"] / 7)
    feats["dow_cos"] = np.cos(2 * np.pi * feats["dayofweek"] / 7)

    # ---------- 2) 滞后特征：过去各时刻的实际负荷 ----------
    # shift(k-1)：lag_1 取 shift(0)=当前值，lag_24 取 shift(23)=昨天同一时刻
    for k in lags:
        feats[f"lag_{k}"] = s.shift(k - 1)

    # ---------- 3) 滚动统计：过去一段时间的平均水平与波动 ----------
    # rolling 只看当前及以前，天然不含未来信息
    for w in roll_windows:
        feats[f"roll_mean_{w}"] = s.rolling(window=w).mean()
        feats[f"roll_std_{w}"] = s.rolling(window=w).std()

    # ---------- 3b) 变化量特征：当前比若干小时前涨了还是跌了 ----------
    # 同样是「现在 - 过去」，不含未来信息。
    # 这类特征能帮模型判断"设备正在启动/正在关停"这种趋势状态。
    if with_diff:
        for k in (1, 24, 168):
            feats[f"diff_{k}"] = s - s.shift(k)

    # ---------- 3c) 分表计量特征：电器层面的运行状态 ----------
    # 依旧只使用「当前及以前」的数据，不存在未来信息。
    for col in extra_series:
        if col not in df.columns:
            raise KeyError(f"数据中缺少列「{col}」，无法构造分表计量特征")
        series = df[col].astype(float)
        for k in (1, 2, 24):
            feats[f"{col}_lag{k}"] = series.shift(k - 1)
        feats[f"{col}_roll24"] = series.rolling(window=24).mean()

    # ---------- 4) 标签：未来 horizon 小时的真实负荷 ----------
    y = s.shift(-horizon).rename("target")

    data = feats.join(y)

    if dropna:
        # 说明：这里会丢掉开头 168 小时（滞后特征还没攒够）
        # 以及每段缺口之后 168 小时（那些行的 lag_168 是 NaN）。
        # 这是诚实的代价——比插值造假好。
        data = data.dropna()

    feature_cols = list(feats.columns)
    return Dataset(X=data[feature_cols], y=data["target"], feature_cols=feature_cols, horizon=horizon)


def build_forecast_dataset(df: pd.DataFrame, horizon: int = 1) -> Dataset:
    """命令行与界面共用特征配置，确保相同参数下能复现实验。"""
    if not 1 <= horizon <= 24:
        raise ValueError("预测步长应为 1 至 24 小时。")
    # 补上目标时刻的昨日同刻，避免多小时预测仍固定使用 lag_24。
    seasonal_lag = 25 - horizon
    lags = LAGS_EXTENDED if seasonal_lag in LAGS_EXTENDED else (*LAGS_EXTENDED, seasonal_lag)
    extra = SUB_METERING if all(col in df for col in SUB_METERING) else ()
    return build_dataset(
        df, horizon=horizon, lags=lags, roll_windows=ROLL_WINDOWS_EXTENDED,
        with_diff=True, extra_series=extra,
    )


def split_by_time(
    ds: Dataset, train_ratio: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """按时间先后切分训练集/测试集——这是时间序列唯一正确的切法。

    【绝对不要用 train_test_split(shuffle=True)】
    随机打乱会把「未来的数据」混进训练集，模型相当于提前看到了答案，
    测试指标会好看好，但上线后完全不准。这是一种隐蔽的作弊。

    这里取前 80% 的时间段训练、后 20% 测试，模拟真实场景：
    用历史数据训练，预测之后发生的事情。
    """
    n = len(ds.X)
    split = int(n * train_ratio)
    if split <= 0 or n - split < 2:
        raise ValueError("有效样本不足，请提供更长的连续小时记录，或调低训练集占比。")

    # 首次测试发生在 t，此时最多只能用到 t 的实测值。按时间而非行数处理缺口。
    cutoff = ds.X.index[split] - pd.Timedelta(hours=ds.horizon)
    n_train = ds.X.index.searchsorted(cutoff, side="right")
    if n_train == 0:
        raise ValueError("训练时段过短，请缩短预测步长或增加连续记录。")
    X_train, X_test = ds.X.iloc[:n_train], ds.X.iloc[split:]
    y_train, y_test = ds.y.iloc[:n_train], ds.y.iloc[split:]
    return X_train, X_test, y_train, y_test
