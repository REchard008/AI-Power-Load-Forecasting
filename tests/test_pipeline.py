r"""
test_pipeline.py —— 核心正确性测试（重点：数据泄漏）

为什么要有这个文件？
  时间序列项目最致命的错误不是"模型不够准"，而是"偷偷用了未来数据"。
  这种错误不会报错，只会让指标异常漂亮，然后答辩时被问一句就露馅。

所以这里用几个小测试把关键性质锁死：
  1. 特征与标签的时间对齐是否正确（lag_1 真的是当前小时，y 真的是下一小时）；
  2. 改变「未来」的某一个值，会不会影响「过去」的特征 —— 如果会，就是泄漏；
  3. 训练集与测试集是否严格按时间先后、无重叠；
  4. 缺失值是否被"诚实地删除"而不是被插值编造；
  5. 评价指标的边界行为（完美预测 → MAE=0、R²=1）；
  6. 数据指纹能否察觉「行数/起止时间/均值都相同、但内容不同」的数据替换；
  7. 训练缓存键是否覆盖数据与全部参数；
  8. 两个不同数据集是否产生不同的模型结果（防止错误复用）；
  9. CSV 时间列识别是否优先按列名、且不把数值列误判为时间；
 10. 上传 CSV 的异常输入是否给出清晰错误。

运行方式（在项目根目录下，不需要安装 pytest）：
    .\.venv\Scripts\python.exe tests\test_pipeline.py

全部通过时会打印 "全部测试通过"。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import compute_metrics          # noqa: E402
from src.features import TARGET, build_dataset, build_forecast_dataset, split_by_time  # noqa: E402
from src.io_utils import (  # noqa: E402
    build_cache_key,
    compute_data_fingerprint,
    detect_time_column,
    standardize_uploaded_csv,
)
from src.models import build_random_forest, build_seasonal_naive  # noqa: E402


def make_series(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """造一条「每个小时都不相同」的小时序列，便于精确定位时间对齐问题。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    values = np.arange(n, dtype=float) + rng.normal(0, 0.01, n)
    return pd.DataFrame({TARGET: values}, index=idx)


def test_feature_target_alignment() -> None:
    """lag_k 必须等于「目标时刻往前 k 小时」的值，y 必须等于下一小时的值。"""
    df = make_series(400)
    s = df[TARGET]
    ds = build_dataset(df)

    # 取一个中间的时刻 t（避开开头 168 小时的预热期）
    t = ds.X.index[200]
    row = ds.X.loc[t]

    assert np.isclose(row["lag_1"], s.loc[t]), "lag_1 应等于当前小时的值"
    assert np.isclose(row["lag_2"], s.loc[t - pd.Timedelta(hours=1)]), "lag_2 应等于 1 小时前的值"
    assert np.isclose(row["lag_24"], s.loc[t - pd.Timedelta(hours=23)]), "lag_24 应等于 23 小时前（昨天同刻）"
    assert np.isclose(row["lag_168"], s.loc[t - pd.Timedelta(hours=167)]), "lag_168 应等于 167 小时前"
    assert np.isclose(ds.y.loc[t], s.loc[t + pd.Timedelta(hours=1)]), "标签应等于下一小时的值"
    print("  [OK] 特征与标签时间对齐正确")


def test_no_future_leakage() -> None:
    """把「未来」某一时刻的值改掉，它之前的特征必须一个字节都不变。

    这是判断有没有泄漏最直接的办法：
    如果特征里混入了未来信息，那么修改未来值一定会影响过去的特征。
    """
    df1 = make_series(600)
    t_future = df1.index[500]

    df2 = df1.copy()
    df2.loc[t_future, TARGET] += 1000.0  # 人为制造一个巨大的"未来变化"

    ds1 = build_dataset(df1)
    ds2 = build_dataset(df2)

    # 只看 t_future 之前的行（这些行的特征只可能用到 t_future 之前的数据）
    past = ds1.X.index[ds1.X.index < t_future]
    assert len(past) > 100, "测试样本太少，无法判断"

    left = ds1.X.loc[past]
    right = ds2.X.loc[past]
    assert np.allclose(left.to_numpy(), right.to_numpy()), (
        "发现数据泄漏：修改未来值后，过去的特征发生了变化！"
    )

    # 标签应当只在 t_future - 1h 那一行发生变化（因为 y(t) = y_{t+1}）
    y_changed = (ds1.y.loc[ds1.y.index < t_future] != ds2.y.loc[ds2.y.index < t_future])
    changed_times = list(ds1.y.index[ds1.y.index < t_future][y_changed])
    assert changed_times == [t_future - pd.Timedelta(hours=1)], (
        f"标签变化的位置不符合预期: {changed_times}"
    )
    print("  [OK] 无未来信息泄漏（改动未来值，过去特征不变）")


def test_time_split_is_ordered() -> None:
    """训练集必须完全早于测试集，且两者不重叠。"""
    ds = build_dataset(make_series(600))
    X_train, X_test, y_train, y_test = split_by_time(ds, train_ratio=0.8)

    assert X_train.index.max() < X_test.index.min(), "训练集的时间必须早于测试集"
    assert len(set(X_train.index) & set(X_test.index)) == 0, "训练集与测试集不能有重叠时刻"
    assert len(X_train) + len(X_test) == len(ds.X), "切分后样本总数应保持不变"
    print(f"  [OK] 按时间切分正确（训练 {len(X_train)} / 测试 {len(X_test)}，无重叠）")


def test_missing_values_are_dropped_not_filled() -> None:
    """中间挖掉一段数据后，这些行应被删除，而不是被插值编造出来。"""
    df = make_series(500)
    gap_start = df.index[300]
    gap_end = df.index[323]           # 24 小时的缺口
    df.loc[gap_start:gap_end, TARGET] = np.nan

    ds = build_dataset(df)

    assert not ds.X.isna().any().any(), "特征里不应残留 NaN"
    assert not ds.y.isna().any(), "标签里不应残留 NaN"
    assert not ds.X.index.isin(pd.date_range(gap_start, gap_end, freq="h")).any(), (
        "缺口所在的小时不应出现在训练数据里"
    )

    # 缺口之后还要再删掉 168 小时（那些行的 lag_168 指向缺口，无法计算）
    after_gap = ds.X.index[ds.X.index > gap_end]
    if len(after_gap) > 0:
        assert after_gap.min() >= gap_end + pd.Timedelta(hours=168), "缺口后 168 小时内应被删除"
    print(f"  [OK] 缺失值被删除而非插值（样本数 500 → {len(ds.X)}）")


def test_metrics_boundaries() -> None:
    """指标函数的边界行为必须正确。"""
    y = np.array([1.0, 2.0, 3.0, 4.0])

    m = compute_metrics(y, y.copy())
    assert np.isclose(m["MAE_kw"], 0.0), "完美预测的 MAE 应为 0"
    assert np.isclose(m["RMSE_kw"], 0.0), "完美预测的 RMSE 应为 0"
    assert np.isclose(m["R2"], 1.0), "完美预测的 R² 应为 1"
    assert np.isclose(m["MAPE_pct"], 0.0), "完美预测的 MAPE 应为 0"

    # 整体偏移 1 个单位
    m2 = compute_metrics(y, y + 1.0)
    assert np.isclose(m2["MAE_kw"], 1.0)
    assert np.isclose(m2["RMSE_kw"], 1.0)

    # 只预测平均值时，R² 应约等于 0
    m3 = compute_metrics(y, np.full_like(y, y.mean()))
    assert abs(m3["R2"]) < 1e-9, "只预测均值时 R² 应为 0"
    print("  [OK] 指标计算边界正确")


def make_csv(hours: int = 600, time_col: str = "datetime", load_col: str = "load") -> bytes:
    """造一份「小时级、带时间列」的 CSV 字节流，用于测试上传解析。"""
    idx = pd.date_range("2020-01-01", periods=hours, freq="h")
    values = 1.0 + 0.5 * np.sin(np.arange(hours) / 24 * 2 * np.pi)
    df = pd.DataFrame({
        time_col: idx.strftime("%Y-%m-%d %H:%M:%S"),
        load_col: values,
    })
    return df.to_csv(index=False).encode("utf-8")


def test_data_fingerprint_detects_same_mean_change() -> None:
    """数据指纹必须能察觉「均值不变、内容改变」的替换。

    旧实现只用"行数 + 起止时间 + 均值"当缓存键，下面这种篡改它会完全察觉不到：
    把一个点抬高、另一个点压低同样幅度，均值分毫不差，但数据已经不是同一份了。
    这正是"不同数据集错误复用旧模型"的根源。
    """
    df = make_series(600, seed=7)
    tampered = df.copy()
    tampered.iloc[0, 0] += 5.0
    tampered.iloc[1, 0] -= 5.0

    # 先证明旧方案的三个特征确实相同
    assert len(df) == len(tampered)
    assert df.index.min() == tampered.index.min()
    assert df.index.max() == tampered.index.max()
    assert np.isclose(df[TARGET].mean(), tampered[TARGET].mean())

    # 再用指纹区分开
    assert compute_data_fingerprint(df) != compute_data_fingerprint(tampered), (
        "均值相同但内容不同的数据产生了相同指纹！"
    )

    # 同样的数据必须得到同样的指纹（可复现）
    assert compute_data_fingerprint(df) == compute_data_fingerprint(df.copy())
    print("  [OK] 数据指纹能区分「均值相同但内容不同」的数据")


def test_cache_key_covers_data_and_all_params() -> None:
    """缓存键必须同时覆盖数据内容和全部训练参数。"""
    df = make_series(600, seed=5)
    base = dict(
        horizon=1,
        train_ratio=0.8,
        model_keys=("forest",),
        n_estimators=300,
        use_sub_metering=True,
    )
    key0 = build_cache_key(df, **base)
    assert key0 == build_cache_key(df, **base), "相同输入应得到相同缓存键"

    variants = {
        "预测步长": dict(base, horizon=2),
        "训练比例": dict(base, train_ratio=0.7),
        "模型选择": dict(base, model_keys=("linear",)),
        "树数量": dict(base, n_estimators=100),
        "分表开关": dict(base, use_sub_metering=False),
    }
    for name, params in variants.items():
        assert build_cache_key(df, **params) != key0, f"{name}变化后缓存键没有变化！"

    changed_data = df.copy()
    changed_data.iloc[0, 0] += 0.5
    assert build_cache_key(changed_data, **base) != key0, "数据变化后缓存键没有变化！"
    print("  [OK] 缓存键覆盖数据 + 5 个训练参数")


def test_different_datasets_do_not_reuse_models() -> None:
    """把同一模型分别训练在两份差异很大的数据上，结果必须明显不同。

    这条测试模拟"换了数据集却复用了旧模型"的后果：
    如果缓存键失效，界面就会拿 A 数据训出来的模型去预测 B 数据，
    预测曲线会整体偏离一个数量级。
    """
    data_a = make_series(800, seed=11)
    data_b = data_a.copy()
    data_b[TARGET] = data_b[TARGET] * 3.0

    assert compute_data_fingerprint(data_a) != compute_data_fingerprint(data_b)

    preds = {}
    for name, data in (("A", data_a), ("B", data_b)):
        ds = build_dataset(data)  # 基础特征，速度快
        X_train, X_test, y_train, _ = split_by_time(ds, train_ratio=0.8)
        model = build_random_forest(n_estimators=10)
        model.fit(X_train, y_train)
        preds[name] = model.predict(X_test)

    ratio = float(np.mean(preds["B"]) / np.mean(preds["A"]))
    assert ratio > 2.0, (
        f"两份数据量级差 3 倍，预测结果却没有分开（比值 {ratio:.2f}），"
        "说明存在错误复用"
    )
    print(f"  [OK] 不同数据集产生不同结果（B/A 预测均值比 {ratio:.2f}）")


def test_csv_time_column_recognition() -> None:
    """标准 CSV 应被正确识别：时间索引、排序、去重、目标列改名。"""
    df, note = standardize_uploaded_csv(make_csv(600))

    assert isinstance(df.index, pd.DatetimeIndex), "索引应被转成 DatetimeIndex"
    assert TARGET in df.columns, "目标列应被统一命名为 active_power_kw"
    assert df.index.is_monotonic_increasing, "时间索引应递增"
    assert int(df.index.duplicated().sum()) == 0, "不应残留重复时间"
    assert "时间列" in note
    print("  [OK] CSV 时间列识别正常")


def test_numeric_columns_not_treated_as_time() -> None:
    """数值列绝不能被当成时间戳。"""
    n = 600

    # 情形 1：只有一个像 20200101 的整数列 + 负荷列 → 应该报"找不到时间列"
    bad = pd.DataFrame({
        "record_code": np.full(n, 20200101, dtype=np.int64),
        "load": np.linspace(1.0, 2.0, n),
    })
    try:
        standardize_uploaded_csv(bad.to_csv(index=False).encode("utf-8"))
    except ValueError as exc:
        assert "时间列" in str(exc), f"错误提示不清晰: {exc}"
    else:
        raise AssertionError("没有时间列时应报错，而不是把整数 20200101 当成时间戳")

    # 情形 2：同时存在数值列 seq 和字符串时间列 ts → 必须选 ts
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    good = pd.DataFrame({
        "seq": np.arange(n),
        "ts": idx.strftime("%Y-%m-%d %H:%M"),
        "load": np.linspace(1.0, 2.0, n),
    })
    out, _ = standardize_uploaded_csv(good.to_csv(index=False).encode("utf-8"))
    assert isinstance(out.index, pd.DatetimeIndex)
    assert out.index[0] == idx[0], "选中的时间列不正确"
    print("  [OK] 数值列不会被误判为时间列")


def test_csv_invalid_inputs_raise_clear_errors() -> None:
    """无效时间 / 缺少数值列 都要给出可读的错误提示。"""
    n = 600

    # 时间列全是乱码
    bad_time = pd.DataFrame({"datetime": ["not-a-date"] * n, "load": np.linspace(1, 2, n)})
    try:
        standardize_uploaded_csv(bad_time.to_csv(index=False).encode("utf-8"))
    except ValueError as exc:
        assert "时间" in str(exc)
    else:
        raise AssertionError("无效时间应报错")

    # 没有数值列
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    no_numeric = pd.DataFrame({
        "datetime": idx.strftime("%Y-%m-%d %H:%M:%S"),
        "note": ["text"] * n,
    })
    try:
        standardize_uploaded_csv(no_numeric.to_csv(index=False).encode("utf-8"))
    except ValueError as exc:
        assert "数值列" in str(exc), f"错误提示不清晰: {exc}"
    else:
        raise AssertionError("没有数值列时应报错")
    print("  [OK] 无效输入给出清晰错误")


def test_detect_time_column_prefers_name() -> None:
    """列名识别应优先于内容推断（date/time 两列分开时选 date）。"""
    n = 10
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    df = pd.DataFrame({
        "value": np.arange(n, dtype=float),
        "date": idx.strftime("%Y-%m-%d"),
        "time": idx.strftime("%H:%M:%S"),
    })
    chosen = detect_time_column(df)
    assert chosen == "date", f"应优先选中 date，实际选了 {chosen}"
    print("  [OK] 时间列按列名优先识别")


def test_target_time_and_seasonal_baseline() -> None:
    df = make_series(800)
    for horizon in (1, 6, 24):
        ds = build_forecast_dataset(df, horizon)
        _, x_test, y_train, y_test = split_by_time(ds)
        assert ds.at_target_time(y_train).index.max() <= x_test.index.min()
        actual = ds.at_target_time(y_test)
        assert np.allclose(actual, df.loc[actual.index, TARGET])
        previous_day = df.loc[actual.index - pd.Timedelta(days=1), TARGET]
        assert np.allclose(build_seasonal_naive(horizon).predict(x_test), previous_day)
    print("  [OK] 提前 1、6、24 小时的目标时刻、训练边界和昨日同刻基线正确")


def test_csv_hourly_gaps_and_duplicates() -> None:
    df = make_series().drop(index=pd.Timestamp("2020-01-02 08:00"))
    duplicate = df.iloc[:1] + 2
    raw = pd.concat([df, duplicate]).rename_axis("datetime").to_csv().encode()
    hourly, _ = standardize_uploaded_csv(raw)
    assert len(hourly) == 600
    assert pd.isna(hourly.loc["2020-01-02 08:00", TARGET])
    assert np.isclose(hourly.iloc[0, 0], df.iloc[0, 0] + 1)
    assert not build_forecast_dataset(hourly).X.empty
    print("  [OK] CSV 重复时间取均值，缺失小时留空")


def main() -> None:
    print("=" * 60)
    print("运行核心正确性测试")
    print("=" * 60)
    tests = [
        test_feature_target_alignment,
        test_no_future_leakage,
        test_time_split_is_ordered,
        test_missing_values_are_dropped_not_filled,
        test_metrics_boundaries,
        test_data_fingerprint_detects_same_mean_change,
        test_cache_key_covers_data_and_all_params,
        test_different_datasets_do_not_reuse_models,
        test_csv_time_column_recognition,
        test_numeric_columns_not_treated_as_time,
        test_csv_invalid_inputs_raise_clear_errors,
        test_detect_time_column_prefers_name,
        test_target_time_and_seasonal_baseline,
        test_csv_hourly_gaps_and_duplicates,
    ]
    for fn in tests:
        fn()

    print()
    print("=" * 60)
    print(f"全部测试通过（{len(tests)} 项）")
    print("=" * 60)


if __name__ == "__main__":
    main()
