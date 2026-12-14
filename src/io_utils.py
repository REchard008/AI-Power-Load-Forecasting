r"""
io_utils.py —— 数据读写辅助：CSV 规范化、时间列识别、数据指纹

为什么把这些逻辑单独抽出来？
  它们原本写在 app.py 里、被 Streamlit 的 @st.cache_data / @st.cache_resource
  包着，结果「纯数据处理逻辑」和「界面缓存」耦合在一起，无法脱离浏览器测试。
  抽出来之后：
    - app.py 只负责界面；
    - tests/test_pipeline.py 可以直接调用这里面的函数做断言。

本文件包含三件事：
  1. detect_time_column()      —— 智能识别 CSV 里的时间列（不误判数值列）
  2. standardize_uploaded_csv() —— 上传 CSV 的完整规范化流程（含清晰的错误提示）
  3. compute_data_fingerprint() / build_cache_key()
                               —— 为训练结果生成可靠缓存键（防止不同数据集复用旧模型）
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

try:  # 以包的方式导入（app.py、tests 用这种）
    from .features import SUB_METERING, TARGET
except ImportError:  # 直接以脚本方式运行时
    from features import SUB_METERING, TARGET


PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
CHINA_CSV = PROCESSED / "china_hourly.csv"
UCI_CSV = PROCESSED / "hourly_load.csv"
CHINA_HOMES = ("T002_U036", "T007_U021", "T007_U029")


def read_household(household: str) -> pd.DataFrame:
    """每次只取一户。中国样本的其他住户不能作为预测特征。"""
    if household == "UCI":
        return pd.read_csv(UCI_CSV, index_col="datetime", parse_dates=True)
    if household not in CHINA_HOMES:
        raise ValueError("请选择内置的中国住户编号或 UCI。")
    df = pd.read_csv(CHINA_CSV, usecols=["datetime", household], index_col="datetime", parse_dates=True)
    return df.rename(columns={household: TARGET})


# ======================================================================== 时间列
# 常见的时间列名（会先做「忽略大小写、空格、下划线、连字符」的归一化再比对）
TIME_COLUMN_NAMES = (
    "datetime",
    "date_time",
    "timestamp",
    "time_stamp",
    "date",
    "time",
    "日期",
    "时间",
    "时刻",
    "时间戳",
    "采集时间",
    "记录时间",
    "数据时间",
)

# 判定"看起来像日期"的特征：必须包含日期分隔符或中文年月日
_DATE_LIKE = re.compile(r"[-/:T年月日]")

# 目标列候选名（优先于"第一个数值列"）
TARGET_NAME_CANDIDATES = (
    TARGET,
    "Global_active_power",
    "global_active_power",
    "power",
    "load",
    "负荷",
    "有功功率",
)

MIN_ROWS = 500


def _normalize_name(name: object) -> str:
    """列名归一化：小写、去掉空格/下划线/连字符，便于匹配 date_time 与 datetime。"""
    return re.sub(r"[\s_\-]", "", str(name)).lower()


def detect_time_column(df: pd.DataFrame) -> str | None:
    """识别 CSV 中的时间列，找不到返回 None。

    识别顺序（从最可靠到最宽松）：
      1. 列名命中常见时间列名（datetime / timestamp / date / time / 时间 ...）；
      2. 该列本来就是 datetime 类型；
      3. 该列是「字符串」，且超过 80% 的样本带有日期分隔符、能被解析成时间。

    【关键：第 3 步只对字符串列生效】
    像 20200101 这样的整数列，如果直接丢给 pd.to_datetime，会被当成纳秒时间戳，
    解析出一个 1970 年的荒谬时间——这正是最容易踩的坑。所以数值列一律不参与
    时间列候选，除非它的列名明确就是时间。
    """
    # ---------- 1) 列名优先 ----------
    lookup: dict[str, str] = {}
    for col in df.columns:
        lookup.setdefault(_normalize_name(col), str(col))
    for candidate in TIME_COLUMN_NAMES:
        key = _normalize_name(candidate)
        if key in lookup:
            return lookup[key]

    # ---------- 2) 已经是 datetime 类型 ----------
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return str(col)

    # ---------- 3) 字符串列 + 日期特征 ----------
    for col in df.columns:
        series = df[col]
        is_text = pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
        if not is_text:
            continue  # 数值列直接跳过，避免 20200101 被误判

        sample = series.dropna().astype(str).head(300)
        if sample.empty:
            continue
        if sample.str.contains(_DATE_LIKE).mean() < 0.8:
            continue

        parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() >= 0.8:
            return str(col)

    return None


# ======================================================================== 上传解析
def standardize_uploaded_csv(raw_bytes: bytes) -> tuple[pd.DataFrame, str]:
    """把用户上传的 CSV 规范化为「小时级、索引为时间、目标列名统一」的 DataFrame。

    返回 (df, 提示信息)。遇到无法处理的情况抛出 ValueError，消息面向用户。

    规范化内容：
      - 自动识别时间列（见 detect_time_column）；
      - 丢弃无效时间、合并重复时间、按时间排序；
      - 识别目标列（优先常见名称，否则取第一个数值列）；
      - 采样间隔小于 1 小时时聚合为小时级；
      - 只保留目标列与分表计量列。
    """
    if not raw_bytes:
        raise ValueError("上传的文件是空的。")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:  # 编码错误、分隔符不对等
        raise ValueError(f"无法按 CSV 解析该文件：{exc}") from exc

    if df.empty:
        raise ValueError("CSV 只有表头、没有数据行。")
    if df.shape[1] < 2:
        raise ValueError(
            f"CSV 只有 {df.shape[1]} 列，至少需要「一列时间 + 一列负荷值」。"
        )

    n_input = len(df)

    # ---------- 1) 时间列 ----------
    time_col = detect_time_column(df)
    if time_col is None:
        shown = "、".join(str(c) for c in list(df.columns)[:8])
        raise ValueError(
            "找不到时间列。请确保 CSV 中有一列时间信息，例如 `datetime`、"
            "`timestamp`、`date` / `time`，格式如 `2020-01-01 00:00`。\n"
            f"当前文件的列：{shown}"
        )

    raw_time = df[time_col].astype("string")
    time_parts = {_normalize_name(c): c for c in df.columns}
    if _normalize_name(time_col) in ("date", "日期"):
        clock = time_parts.get("time") or time_parts.get("时间")
        if clock:
            raw_time = raw_time + " " + df.pop(clock).astype("string")
    parsed_time = pd.to_datetime(raw_time, errors="coerce", format="mixed")
    n_bad_time = int(parsed_time.isna().sum())
    if parsed_time.notna().sum() == 0:
        raise ValueError(
            f"时间列「{time_col}」里没有任何可解析的时间。"
            "请检查格式，例如 `2020-01-01 00:00:00` 或 `01/01/2020`。"
        )

    df = df.drop(columns=[time_col])
    df.index = pd.DatetimeIndex(parsed_time, name="datetime")
    df = df[df.index.notna()]

    # ---------- 2) 排序与去重 ----------
    df = df.sort_index()
    duplicated = df.index.duplicated(keep="first")
    n_dup = int(duplicated.sum())

    # ---------- 3) 目标列 ----------
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    target_col = next((c for c in TARGET_NAME_CANDIDATES if c in df.columns), None)

    if target_col is None:
        if not numeric_cols:
            raise ValueError(
                "CSV 中除时间列外没有任何数值列，无法作为负荷值。"
                f"当前列：{'、'.join(str(c) for c in df.columns)}"
            )
        target_col = numeric_cols[0]

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    if df[target_col].notna().sum() == 0:
        raise ValueError(f"目标列「{target_col}」全部为空或无法转换为数值，请检查数据。")

    df = df.rename(columns={target_col: TARGET})

    # ---------- 4) 只保留需要的列，并统一到小时级 ----------
    keep = [TARGET] + [c for c in SUB_METERING if c in df.columns]
    df = df[keep]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    if n_dup:
        df = df.groupby(level=0).mean()
    diffs = df.index.to_series().diff().dropna()
    hour = pd.Timedelta(hours=1)
    if not diffs.empty and diffs.median() > hour:
        raise ValueError("采样过稀，请使用每小时至少采集一次的功率数据。")
    if df.index.max() - df.index.min() > pd.Timedelta(days=365 * 100):
        raise ValueError("时间跨度超过 100 年，请检查日期格式及异常年份。")
    if (diffs % hour != pd.Timedelta(0)).any():
        df = df.resample("h").mean()
        freq_note = "已按自然小时取平均值"
    else:
        df = df.asfreq("h")
        freq_note = "按小时对齐，缺失时段保留为空值"

    # 聚合后可能出现全空行（原始数据在该小时完全缺失），保留 NaN 由特征工程处理
    valid_hours = int(df[TARGET].count())
    if valid_hours < MIN_ROWS:
        raise ValueError(
            f"有效负荷仅覆盖 {valid_hours} 小时，请提供至少 {MIN_ROWS} 小时的有效数据。"
        )

    note = (
        f"时间列 `{time_col}`；目标列 `{target_col}`；"
        f"输入 {n_input:,} 行，丢弃无效时间 {n_bad_time} 行，合并重复时间 {n_dup} 行；"
        f"{freq_note}；有效 {valid_hours:,} 小时。"
    )
    return df, note


# ======================================================================== 数据指纹
def compute_data_fingerprint(df: pd.DataFrame) -> str:
    """对 DataFrame 的「内容 + 索引」计算 SHA256 指纹。

    为什么不能只看行数/起止时间/均值？
      两个不同的数据集完全可能在这三项上相同（例如把某些点抬高、另一些点压低，
      均值恰好不变），这时旧模型就会被错误复用，指标张冠李戴。
      hash_pandas_object 会逐行逐列地哈希实际数值与索引，任何一个单元格变化
      都会让指纹改变。

    返回：64 位十六进制字符串。
    """
    if df is None or len(df) == 0:
        return "empty"

    hashed = pd.util.hash_pandas_object(df, index=True).to_numpy(dtype=np.uint64)
    digest = hashlib.sha256()
    # 把形状与列名也纳入，避免"同内容不同列名"被当成同一份数据
    digest.update(f"{df.shape}|{'|'.join(map(str, df.columns))}".encode("utf-8"))
    digest.update(hashed.tobytes())
    return digest.hexdigest()


def build_cache_key(
    df: pd.DataFrame,
    *,
    horizon: int,
    train_ratio: float,
    model_keys: tuple,
    n_estimators: int,
    use_sub_metering: bool,
) -> str:
    """生成训练结果的缓存键 = 数据指纹 + 全部影响结果的参数。

    任何一项变化都会得到不同的键，从而触发重新训练：
      - 换数据集 / 上传新文件（数据指纹变）
      - 预测步长、训练集比例、模型选择、树数量、是否用分表计量（参数变）
    """
    parts = [
        compute_data_fingerprint(df),
        f"horizon={horizon}",
        f"train_ratio={float(train_ratio):.4f}",
        f"models={','.join(map(str, model_keys))}",
        f"trees={int(n_estimators)}",
        f"sub_metering={int(bool(use_sub_metering))}",
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
