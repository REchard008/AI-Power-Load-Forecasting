r"""
data_loader.py —— 阶段 1：数据读取、清洗，并聚合成小时级负荷序列

这个文件负责三件事：
  1. 把 UCI 原始 txt（分号分隔、缺失值写成 ?）读进 pandas；
  2. 清洗：合并日期时间、排序、查重复、查缺失；
  3. 聚合：把「1 分钟」数据降采样成「1 小时」数据，并画历史曲线。

为什么必须降到小时级？
  原始数据有约 207 万行（1 分钟粒度）。一周内用 RandomForest 直接训练
  ​​分钟级数据非常慢；降到小时级后约 3.4 万行，既能当天跑通，也更贴近
  电力系统里"小时负荷曲线"的业务视角。

运行方式（在项目根目录下）：
    .\.venv\Scripts\python.exe src\data_loader.py

预期输出：
  1. 终端打印一份数据概览（行数、时间范围、缺失比例等）；
  2. 生成 outputs\history.png（全时段日平均 + 某一周小时曲线）；
  3. 生成 data\processed\hourly_load.csv（后面阶段直接读这个，省时间）。
"""

from pathlib import Path

import pandas as pd

# 统一的绘图风格（中文字体 + 只存 PNG 不弹窗），详见 src/plot_style.py
try:
    from plot_style import plt, setup_chinese_font
except ImportError:  # 当以「模块」方式从项目根目录导入时
    from src.plot_style import plt, setup_chinese_font

# ---------------------------------------------------------------- 路径设置
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "household_power_consumption.txt"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
HOURLY_CSV = PROCESSED_DIR / "hourly_load.csv"
HISTORY_PNG = OUTPUT_DIR / "history.png"

# 原始列名 -> 本项目使用的列名（更短、更明确，方便后面写模型）
COLUMN_MAP = {
    "Global_active_power": "active_power_kw",     # 家庭总有功功率（kW）
    "Global_reactive_power": "reactive_power_kw",  # 无功功率（kW）
    "Voltage": "voltage_v",                        # 电压（V）
    "Global_intensity": "intensity_a",             # 电流（A）
    "Sub_metering_1": "kitchen_wh",                # 厨房用电（Wh）
    "Sub_metering_2": "laundry_wh",                # 洗衣房用电（Wh）
    "Sub_metering_3": "water_heater_ac_wh",        # 热水器/空调（Wh）
}

# 目标变量：我们用「家庭总有功功率」做预测对象
TARGET = "active_power_kw"


def load_raw_minute_data(path: Path = RAW_FILE) -> pd.DataFrame:
    """读取 1 分钟粒度的原始数据，返回带 DatetimeIndex 的 DataFrame。

    两个关键细节（很容易踩坑）：
      - 分隔符是分号 ; 而不是逗号
      - 缺失值在文件里是 `?`，必须通过 na_values 告诉 pandas，
        否则整列会被读成字符串类型，后面算数就会报错
    """
    if not path.exists():
        raise FileNotFoundError(
            f"找不到原始数据：{path}\n"
            "请先按 data/README.md 的说明下载数据集并放到 data/raw/ 下。"
        )

    df = pd.read_csv(
        path,
        sep=";",
        na_values=["?"],   # 缺失值标记
        low_memory=False,
    )

    # 把 Date + Time 两列合并成一个真正的时间列
    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    df = df.drop(columns=["Date", "Time"])
    df = df.rename(columns=COLUMN_MAP)
    df = df.set_index("datetime").sort_index()

    # 所有测量列转成数值型（防止个别脏数据把列变成 object）
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """把分钟级数据聚合成小时级（每个小时取平均值）。

    注意：
      - resample("h").mean() 遇到整小时全缺失时会得到 NaN，
        这种"整小时缺口"要单独统计，后面建模时才知道数据有多可靠。
      - 这里不做任何"未来信息"的插补，只是把同一小时内的分钟值平均，
        属于同一时刻内部的聚合，不会造成数据泄漏。
    """
    hourly = df.resample("h").mean()
    return hourly


def print_overview(raw: pd.DataFrame, hourly: pd.DataFrame) -> None:
    """打印数据概览，让人一眼看出数据质量。"""
    n_raw = len(raw)
    n_dup = int(raw.index.duplicated().sum())
    t0, t1 = raw.index.min(), raw.index.max()

    # 按小时分箱时，第一个箱从 t0 所在的整点算起（例如 17:24 归入 17:00 这一箱），
    # 所以"应有箱数"要用对齐到整点的时间差来算，否则会少算 1 个、出现负数缺口
    span_hours = int((t1.floor("h") - t0.floor("h")) / pd.Timedelta(hours=1)) + 1
    n_hourly = len(hourly)
    n_gap = span_hours - n_hourly

    missing_raw = raw[TARGET].isna().mean() * 100
    missing_hourly = hourly[TARGET].isna().mean() * 100

    print("=" * 60)
    print("数据概览")
    print("=" * 60)
    print(f"原始记录数        : {n_raw:,} 条（1 分钟粒度）")
    print(f"时间范围          : {t0}  →  {t1}")
    print(f"时间跨度          : {span_hours / 24 / 30.44:.1f} 个月（约 {span_hours / 24:.0f} 天）")
    print(f"重复时间戳        : {n_dup} 条")
    print(f"测量列数量        : {len(raw.columns)} 列")
    print()
    print(f"小时级记录数      : {n_hourly:,} 条")
    print(f"应有小时数        : {span_hours:,} 条")
    print(f"整小时缺口        : {n_gap:,} 条（{n_gap / span_hours * 100:.2f}%）")
    print()
    print(f"[{TARGET}] 分钟级缺失: {missing_raw:.2f}%")
    print(f"[{TARGET}] 小时级缺失: {missing_hourly:.2f}%")
    print()

    s = hourly[TARGET].dropna()
    print(f"[{TARGET}] 统计（小时级，单位 kW）")
    print(f"  平均值 : {s.mean():8.3f}")
    print(f"  中位数 : {s.median():8.3f}")
    print(f"  最大值 : {s.max():8.3f}")
    print(f"  最小值 : {s.min():8.3f}")
    print(f"  标准差 : {s.std():8.3f}")
    print("=" * 60)


def plot_history(hourly: pd.DataFrame, path: Path = HISTORY_PNG) -> None:
    """画两张图：全时段的日平均曲线 + 某一周的逐小时曲线。"""
    setup_chinese_font()  # 先设置中文字体，否则标题里的汉字会变方块
    series = hourly[TARGET]

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), dpi=120)

    # 上图：全时段。每天 24 个点平均成 1 个点，否则 3.4 万个点挤在一起看不清
    daily = series.resample("D").mean()
    axes[0].plot(daily.index, daily.values, linewidth=0.7, color="#1f77b4")
    axes[0].set_title("家庭总有功功率：全时段日平均（2006-12 至 2010-11）")
    axes[0].set_ylabel("功率 (kW)")
    axes[0].grid(alpha=0.3)

    # 下图：挑一个有代表性的完整周，看清"小时级"的日周期规律
    week = series.loc["2010-01-11":"2010-01-18"]
    axes[1].plot(week.index, week.values, linewidth=1.2, color="#d62728")
    axes[1].set_title("家庭总有功功率：2010-01-11 至 2010-01-18 逐小时曲线")
    axes[1].set_xlabel("时间")
    axes[1].set_ylabel("功率 (kW)")
    axes[1].grid(alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"历史曲线已保存: {path}")


def main() -> None:
    print("正在读取原始数据（约 127 MB，首次需要几秒钟）...")
    raw = load_raw_minute_data()
    print(f"读取完成，共 {len(raw):,} 行\n")

    hourly = to_hourly(raw)
    print_overview(raw, hourly)

    # 保存小时级数据，后面阶段直接读，不用每次重解析 127 MB
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(HOURLY_CSV, encoding="utf-8-sig")
    print(f"小时级数据已保存: {HOURLY_CSV}")
    print()

    plot_history(hourly)
    print("\n阶段 1 完成。")


if __name__ == "__main__":
    main()
