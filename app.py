r"""
app.py —— 阶段 3：Streamlit 交互式可视化界面

运行方式（在项目根目录下）：
    .\.venv\Scripts\streamlit.exe run app.py

浏览器会自动打开 http://localhost:8501

界面能做什么：
  1. 用内置示例数据，或上传自己的 CSV；
  2. 调整预测步长、训练集比例、模型参数，实时重新训练；
  3. 查看数据概览、历史曲线、预测曲线、指标对比、特征重要性。

【重要】界面上会明确标注：
  - 这是家庭用电数据，不是电网负荷；
  - 这是学习原型，不是生产系统。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.evaluation import compute_metrics  # noqa: E402
from src.features import (  # noqa: E402
    LAGS_EXTENDED,
    ROLL_WINDOWS_EXTENDED,
    SUB_METERING,
    TARGET,
    build_dataset,
    split_by_time,
)
from src.models import (  # noqa: E402
    build_linear_regression,
    build_persistence,
    build_random_forest,
    build_seasonal_naive,
    model_display_name,
)
from src.io_utils import build_cache_key, standardize_uploaded_csv  # noqa: E402

HOURLY_CSV = ROOT / "data" / "processed" / "hourly_load.csv"

# 模型代号 -> (中文名, 构造函数)
MODEL_REGISTRY = {
    "persistence": ("基线①持久化（下一小时≈当前）", lambda n: build_persistence()),
    "seasonal": ("基线②季节朴素（≈昨天同一时刻）", lambda n: build_seasonal_naive()),
    "linear": ("模型①线性回归", lambda n: build_linear_regression()),
    "forest": ("模型②随机森林", lambda n: build_random_forest(n_estimators=n, min_samples_leaf=2)),
}

st.set_page_config(
    page_title="家庭用电负荷预测",
    page_icon="⚡",
    layout="wide",
)


# ==================================================================== 数据加载
@st.cache_data(show_spinner=False)
def load_demo_data() -> pd.DataFrame:
    """读取 data_loader.py 生成的示例数据。"""
    if not HOURLY_CSV.exists():
        return pd.DataFrame()
    return pd.read_csv(HOURLY_CSV, index_col="datetime", parse_dates=True)


@st.cache_data(show_spinner=False)
def parse_uploaded_csv(raw_bytes: bytes) -> tuple[pd.DataFrame, str]:
    """上传 CSV 的解析入口。

    真正的解析逻辑在 src/io_utils.standardize_uploaded_csv()——
    那里是纯 pandas 代码，可以脱离 Streamlit 单独测试；
    这里只负责套一层 @st.cache_data，避免同一份文件重复解析。
    """
    return standardize_uploaded_csv(raw_bytes)


# ==================================================================== 训练流程
@st.cache_resource(show_spinner=False)
def run_training(
    _df: pd.DataFrame,   # 下划线开头 = 不参与 Streamlit 哈希（数据指纹由 cache_key 负责）
    cache_key: str,      # 数据指纹 + 全部训练参数 的 SHA256，见 src/io_utils.build_cache_key
    horizon: int,
    train_ratio: float,
    model_keys: tuple,
    n_estimators: int,
    use_sub_metering: bool,
) -> dict:
    """构造特征 → 切分 → 训练选中的模型 → 返回全部结果。

    【缓存键为什么必须包含数据指纹】
    这个函数被 @st.cache_resource 缓存，只要「参数完全相同」就复用上次的模型。
    但 _df 带下划线、不参与哈希，如果 cache_key 只写"行数 + 起止时间 + 均值"，
    那么两份不同的数据集完全可能得到相同的键——例如把一部分点抬高、另一部分
    压低，均值恰好不变。这时界面会拿旧模型去预测新数据，指标和曲线全部错位，
    而且不会报任何错误（最危险的一类 bug）。

    现在 cache_key = SHA256(数据内容与索引的哈希 + 步长 + 比例 + 模型 + 树数 + 分表开关)，
    任何一个变化都会让键不同，从而强制重新训练。
    """
    extra = SUB_METERING if use_sub_metering else ()
    ds = build_dataset(
        _df,
        target=TARGET,
        horizon=horizon,
        lags=LAGS_EXTENDED,
        roll_windows=ROLL_WINDOWS_EXTENDED,
        with_diff=True,
        extra_series=extra,
    )
    X_train, X_test, y_train, y_test = split_by_time(ds, train_ratio=train_ratio)

    models, preds, results = {}, {}, {}
    for key in model_keys:
        display, factory = MODEL_REGISTRY[key]
        model = factory(n_estimators)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        models[key] = model
        preds[display] = pd.Series(pred, index=y_test.index)
        results[display] = compute_metrics(y_test.to_numpy(), pred)

    importances = None
    if "forest" in models:
        rf = models["forest"]
        importances = pd.Series(rf.feature_importances_, index=ds.feature_cols).sort_values(ascending=False)

    return {
        "ds": ds,
        "y_test": y_test,
        "preds": preds,
        "results": results,
        "importances": importances,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "test_start": X_test.index.min(),
        "test_end": X_test.index.max(),
    }


# ==================================================================== 页面组件
def sidebar() -> dict:
    st.sidebar.title("⚡ 负荷预测控制台")
    st.sidebar.caption("基于机器学习的家庭用电负荷预测原型")

    st.sidebar.subheader("1. 数据来源")
    source = st.sidebar.radio(
        "选择数据",
        ["内置示例数据（UCI 家庭用电）", "上传我的 CSV"],
        label_visibility="collapsed",
    )
    uploaded = None
    if source == "上传我的 CSV":
        uploaded = st.sidebar.file_uploader("选择一个 CSV 文件", type=["csv"])

    st.sidebar.subheader("2. 预测设置")
    horizon = st.sidebar.slider(
        "预测步长（提前几小时）", min_value=1, max_value=24, value=1,
        help=(
            "1 = 预测下一小时。\n\n"
            "本项目采用「单步滚动预测」：每一步都用**真实**历史观测值构造特征，"
            "不是把预测值当成后续输入连续外推。"
        ),
    )
    if horizon > 1:
        st.sidebar.caption(
            f"⚠️ 当前为「用 t 时刻的真实历史预测 t+{horizon} 小时」，"
            "并非一次性输出未来连续曲线（详见「说明与局限」）。"
        )
    train_ratio = st.sidebar.slider(
        "训练集占比", min_value=0.6, max_value=0.9, value=0.8, step=0.05,
        help="按时间顺序取前 N% 训练、后 (1-N)% 测试，不会打乱",
    )

    st.sidebar.subheader("3. 模型选择")
    model_keys = st.sidebar.multiselect(
        "要对比的模型",
        options=list(MODEL_REGISTRY.keys()),
        default=["persistence", "linear", "forest"],
        format_func=lambda k: MODEL_REGISTRY[k][0],
    )
    n_estimators = st.sidebar.slider(
        "随机森林树的数量", min_value=50, max_value=500, value=300, step=50,
        help="树越多越稳，但训练越慢",
    )

    return {
        "source": source,
        "uploaded": uploaded,
        "horizon": horizon,
        "train_ratio": train_ratio,
        "model_keys": tuple(model_keys),
        "n_estimators": n_estimators,
    }


def show_overview(df: pd.DataFrame, note: str = "") -> None:
    st.subheader("数据概览")
    if note:
        st.caption(note)

    s = df[TARGET]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("记录数", f"{len(df):,} 小时")
    c2.metric("时间跨度", f"{(df.index.max() - df.index.min()).days:,} 天")
    c3.metric("目标列缺失", f"{s.isna().mean() * 100:.2f}%")
    c4.metric("平均负荷", f"{s.mean():.2f} kW")

    st.caption(
        f"时间范围：{df.index.min():%Y-%m-%d %H:%M} → {df.index.max():%Y-%m-%d %H:%M}"
        f"　|　目标字段：`{TARGET}`（单位 kW）"
    )


def plot_history(df: pd.DataFrame) -> None:
    s = df[TARGET]
    daily = s.resample("D").mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily.index, y=daily.values, mode="lines", name="日平均负荷",
        line=dict(color="#1f77b4", width=1.2),
        hovertemplate="%{x|%Y-%m-%d}<br>%{y:.3f} kW<extra></extra>",
    ))
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="功率 (kW)", xaxis_title="时间",
        title="全时段日平均负荷",
    )
    st.plotly_chart(fig, width="stretch")

    # 逐小时曲线（可缩放）
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=s.index, y=s.values, mode="lines", name="逐小时负荷",
        line=dict(color="#d62728", width=1),
        hovertemplate="%{x|%Y-%m-%d %H:%M}<br>%{y:.3f} kW<extra></extra>",
    ))
    fig2.update_layout(
        height=380, margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="功率 (kW)", xaxis_title="时间（可拖动下方滑块缩放）",
        title="逐小时负荷曲线",
    )
    fig2.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.06)
    # 默认只看最后 30 天，避免 3 万多个点挤在一起
    recent_start = s.index.max() - pd.Timedelta(days=30)
    fig2.update_xaxes(range=[recent_start, s.index.max()])
    st.plotly_chart(fig2, width="stretch")


def plot_predictions(result: dict) -> None:
    y_test = result["y_test"]
    preds = result["preds"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_test.index, y=y_test.values, mode="lines", name="真实值",
        line=dict(color="#333333", width=1.0),
    ))
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    for (name, p), c in zip(preds.items(), colors):
        fig.add_trace(go.Scatter(
            x=p.index, y=p.values, mode="lines", name=name,
            line=dict(color=c, width=1.0), opacity=0.85,
        ))

    fig.update_layout(
        height=460, margin=dict(l=10, r=10, t=70, b=10),
        yaxis_title="功率 (kW)", xaxis_title="时间（可拖动下方滑块缩放）",
        # 标题靠左、图例靠右，避免两者重叠（之前标题压在图例上）
        title=dict(text="测试集：真实值 vs 预测值", x=0.01, xanchor="left",
                   y=0.98, yanchor="top"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=1.0, xanchor="right"),
    )
    fig.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.06)
    recent_start = y_test.index.max() - pd.Timedelta(days=14)
    fig.update_xaxes(range=[recent_start, y_test.index.max()])
    st.plotly_chart(fig, width="stretch")


def show_metrics(result: dict) -> None:
    rows = []
    for name, m in result["results"].items():
        rows.append({
            "模型": name,
            "MAE (kW)": round(m["MAE_kw"], 4),
            "RMSE (kW)": round(m["RMSE_kw"], 4),
            "MAPE (%)": round(m["MAPE_pct"], 2),
            "R²": round(m["R2"], 4),
        })
    frame = pd.DataFrame(rows)

    st.subheader("测试集指标对比")
    st.dataframe(frame, width="stretch", hide_index=True)

    # 卡片形式突出最好的模型
    best = frame.loc[frame["MAE (kW)"].idxmin()]
    c1, c2, c3 = st.columns(3)
    c1.metric("最优模型", best["模型"].split("（")[0])
    c2.metric("MAE", f"{best['MAE (kW)']:.3f} kW")
    c3.metric("R²", f"{best['R²']:.3f}")

    if "基线①持久化（下一小时≈当前）" in result["results"] and "forest" in MODEL_REGISTRY:
        base = result["results"]["基线①持久化（下一小时≈当前）"]["MAE_kw"]
        for name, m in result["results"].items():
            if "随机森林" in name:
                st.caption(
                    f"随机森林相对持久化基线：MAE {base:.4f} → {m['MAE_kw']:.4f} kW，"
                    f"降低 {(base - m['MAE_kw']) / base * 100:.1f}%"
                )


def plot_importance(result: dict) -> None:
    imp = result["importances"]
    if imp is None:
        st.info("请在上方勾选「随机森林」才能查看特征重要性。")
        return

    top = imp.head(15)[::-1]
    fig = go.Figure(go.Bar(
        x=top.values * 100, y=top.index, orientation="h",
        marker_color="#2a6fdb",
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        height=480, margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="重要性 (%)", title="随机森林特征重要性（前 15 位）",
    )
    st.plotly_chart(fig, width="stretch")


# ==================================================================== 主程序
def main() -> None:
    params = sidebar()

    st.title("⚡ 家庭用电负荷预测系统")
    st.warning(
        "**数据说明**：本项目使用法国一户住宅的公开用电数据，"
        "**不是**区域电网或省级电网负荷数据。"
        "结果仅用于学习与流程验证，不代表任何生产系统的性能。"
    )

    # ---------------- 取数据 ----------------
    note = ""
    try:
        if params["source"].startswith("内置"):
            df = load_demo_data()
            if df.empty:
                st.error(
                    "找不到 `data/processed/hourly_load.csv`。\n\n"
                    "请先在项目根目录运行：\n\n"
                    "```powershell\n.\\\\.venv\\\\Scripts\\\\python.exe src\\\\data_loader.py\n```"
                )
                st.stop()
            note = "使用 `data/processed/hourly_load.csv`（由 data_loader.py 生成）"
        else:
            if params["uploaded"] is None:
                st.info("请在左侧上传一个 CSV 文件，或切换到「内置示例数据」。")
                st.stop()
            df, note = parse_uploaded_csv(params["uploaded"].getvalue())
    except Exception as exc:  # 把解析错误友好地告诉用户
        st.error(f"数据读取失败：{exc}")
        st.stop()

    if not params["model_keys"]:
        st.warning("请至少选择一个模型。")
        st.stop()

    show_overview(df, note)

    # ---------------- 训练 ----------------
    use_sub = all(c in df.columns for c in SUB_METERING)
    if not use_sub:
        st.caption("⚠️ 数据中缺少分表计量列，将使用「只有总表数据」的特征集（精度会略低）。")

    # 缓存键 = 数据内容指纹 + 全部训练参数（任一变化都会重新训练）
    cache_key = build_cache_key(
        df,
        horizon=params["horizon"],
        train_ratio=params["train_ratio"],
        model_keys=params["model_keys"],
        n_estimators=params["n_estimators"],
        use_sub_metering=use_sub,
    )

    with st.spinner("正在构造特征并训练模型（第一次通常需要 10～20 秒）..."):
        result = run_training(
            df,
            cache_key,
            params["horizon"],
            params["train_ratio"],
            params["model_keys"],
            params["n_estimators"],
            use_sub,
        )

    st.caption(
        f"训练样本 {result['n_train']:,} 条　|　测试样本 {result['n_test']:,} 条　|　"
        f"测试时段 {result['test_start']:%Y-%m-%d} → {result['test_end']:%Y-%m-%d}　|　"
        f"预测步长 {params['horizon']} 小时"
    )

    # ---------------- 展示 ----------------
    tab1, tab2, tab3, tab4 = st.tabs(["📈 历史数据", "🎯 模型评估", "🔍 特征重要性", "ℹ️ 说明与局限"])

    with tab1:
        plot_history(df)

    with tab2:
        show_metrics(result)
        plot_predictions(result)

        out = pd.DataFrame({"真实值": result["y_test"]})
        for name, p in result["preds"].items():
            out[name] = p
        out.index.name = "预测时刻"
        st.download_button(
            "下载预测结果 CSV",
            out.to_csv().encode("utf-8-sig"),
            file_name="predictions.csv",
            mime="text/csv",
        )

    with tab3:
        plot_importance(result)

    with tab4:
        st.markdown(
            """
### 这个系统做了什么

1. 读取**小时级**家庭用电负荷序列；
2. 构造日历特征（小时/星期/月份）、滞后特征、滚动统计、变化量、
   以及分表计量特征；
3. 按时间顺序切分训练集与测试集（**绝不随机打乱**）；
4. 用持久化基线、线性回归、随机森林进行预测并比较指标。

### 预测方式的边界（很重要）

本项目采用**单步滚动预测（one-step-ahead rolling evaluation）**：

- 模型每次只预测「下一个时间点」，第 t 小时用**真实观测到**的历史值构造特征；
- 评估时逐个时间点滑动，每个点都重新取用真实历史，**不存在误差累积**；
- 这等价于"每小时更新一次的短期预测"，是负荷预测研究里常见的基准评估方式。

它**不等于**"一次性输出未来 24 小时曲线"：

| | 本项目现状 | 一次性多步预测 |
|---|---|---|
| 特征输入 | 真实历史观测值 | 前面几步的**预测值** |
| 输出 | 单个时间点 | 未来 24 小时连续曲线 |
| 误差 | 不累积 | 逐步累积，越往后越差 |
| 典型用途 | 算法效果评估 | 日前调度计划（需专门训练与验证） |

因此：

- 把「预测步长」调到 24，得到的是"用 t 时刻真实历史预测 t+24 时刻"的
  直接多步预测，**仍然不是**一条连续的 24 小时曲线；
- 本项目**没有实现、也没有验证过**电网生产级的日前负荷预测；
- 要真正做"未来 24 小时曲线"，需要递归外推或直接多输出建模，并单独评估
  误差累积——这是我列在后续计划里的工作。

### 关于精度的诚实说明

- 相邻小时负荷的相关系数约 0.678，所以"下一小时≈当前小时"的 R² 理论上限只有约 0.356；
- 随机森林能超过这个上限，是因为它利用了日周期、周周期和电器运行状态；
- 剩余误差主要来自单户用电本身的随机性，**不是模型没调好**。

### 已知局限

| 局限 | 说明 |
|---|---|
| 不是电网数据 | 单户家庭，不能外推到区域电网负荷预测 |
| 尖峰欠预测 | 真实高负荷时刻的预测值偏低，对电网是安全隐患 |
| 单一数据源 | 仅一户、一个国家、一段时间 |
| 评估方式有限 | 只做了单步滚动评估，未验证递推式的多步预测 |
| 预测步长有限 | 主要验证了提前 1 小时 |

**本项目是学习与验证性质的原型，不是生产系统。**
            """
        )


if __name__ == "__main__":
    main()
