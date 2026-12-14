r"""在项目根目录运行 .\.venv\Scripts\python.exe -m streamlit run app.py。"""
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from src import charts
from src.evaluation import compute_metrics, metrics_to_frame
from src.features import SUB_METERING, TARGET, build_forecast_dataset, split_by_time
from src.io_utils import (CHINA_CSV, CHINA_HOMES, UCI_CSV, build_cache_key,
                          read_household, standardize_uploaded_csv)
from src.models import (build_linear_regression, build_persistence,
                        build_random_forest, build_seasonal_naive)

ROOT = Path(__file__).resolve().parent
MODELS = {"persistence": "持久化", "seasonal": "昨日同刻", "linear": "线性回归", "forest": "随机森林"}
PAGES = ["历史负荷", "模型评估", "特征重要性", "方法与局限"]


@st.cache_data(show_spinner=False, max_entries=4)
def read_demo(household, modified_ns):
    """将文件修改时间纳入缓存，重新清洗数据后自动读取新版。"""
    return read_household(household)


@st.cache_data(show_spinner=False, max_entries=3)
def read_upload(raw):
    return standardize_uploaded_csv(raw)


@st.cache_data(show_spinner=False, max_entries=6)
def run_training(_df, cache_key, horizon, train_ratio, model_keys, n_estimators):
    """cache_key 包含整份数据的指纹。只缓存预测和统计量，释放训练后的森林。"""
    ds = build_forecast_dataset(_df, horizon)
    x_train, x_test, y_train, y_test = split_by_time(ds, train_ratio)
    actual = ds.at_target_time(y_test)
    frame = actual.to_frame("实测负荷")
    factories = {
        "persistence": build_persistence,
        "seasonal": lambda: build_seasonal_naive(horizon),
        "linear": build_linear_regression,
        "forest": lambda: build_random_forest(n_estimators=n_estimators, min_samples_leaf=2),
    }
    scores = {}
    importance = None
    for key in model_keys:
        name = MODELS[key]
        model = factories[key]()
        model.fit(x_train, y_train)
        frame[name] = model.predict(x_test)
        scores[name] = compute_metrics(actual, frame[name])
        if key == "forest":
            importance = pd.Series(model.feature_importances_, index=ds.feature_cols).sort_values(ascending=False)
    return frame, scores, importance, len(x_train), len(ds.X) - len(x_train) - len(x_test)


def sidebar():
    with st.sidebar:
        st.html('<div class="brand"><span class="logo"></span>预测工作台</div>')
        st.markdown("**数据来源**")
        source = st.selectbox("数据来源", ["中国住宅", "法国住宅 · UCI", "上传 CSV"],
                              label_visibility="collapsed")
        uploaded = None
        if source == "中国住宅":
            source = st.selectbox("匿名住户", CHINA_HOMES, key="china_home")
            st.caption(":material/electric_meter: 整点净有功功率 · 北京时间")
        elif source == "上传 CSV":
            uploaded = st.file_uploader("选择 CSV", type="csv", label_visibility="collapsed")
        else:
            source = "UCI"
            st.caption(":material/database: Sceaux · 小时平均有功功率")
        st.divider()
        st.markdown("**预测参数**")
        horizon = st.slider("预测步长", 1, 24, 1, format="%d 小时",
                            help="每次用已观测到的历史，预测指定小时后的一个值。")
        ratio = st.slider("训练集占比", 60, 90, 80, 5, format="%d%%",
                          help="按时间先后划分，余下的样本用于测试。")
        st.divider()
        st.markdown("**对比模型**")
        selected = tuple(k for k, name in MODELS.items() if st.checkbox(name, value=True, key=k))
        trees = 300
        if "forest" in selected:
            trees = st.select_slider("随机森林树数", options=list(range(50, 501, 50)), value=300)
        if not selected:
            st.caption("请至少勾选一个模型。")
        run = st.button("运行评估", icon=":material/play_arrow:", type="primary", width="stretch",
                        disabled=not selected or (source == "上传 CSV" and uploaded is None))
    return source, uploaded, horizon, ratio / 100, selected, trees, run


def load_data(source, uploaded):
    if source != "上传 CSV":
        path = UCI_CSV if source == "UCI" else CHINA_CSV
        if not path.is_file():
            st.error(f"缺少内置数据 {path.name}，请从项目恢复该文件，或切换数据来源。")
            st.stop()
        title = "法国住宅 · UCI" if source == "UCI" else f"中国住宅 · {source} · 整点净有功功率"
        return read_demo(source, path.stat().st_mtime_ns), title, ""
    if uploaded is None:
        st.info("请在侧栏选择 UTF-8 编码的 CSV，至少包含 500 小时的有效负荷。")
        st.markdown("建议使用 `datetime` 时间列和 `active_power_kw` 有功功率列（kW）。也支持更密集的采样，系统会按小时取平均。")
        if UCI_CSV.is_file():
            sample = read_demo("UCI", UCI_CSV.stat().st_mtime_ns)[[TARGET]].head(720)
            download(sample, "下载示例 CSV", "sample.csv")
        st.stop()
    df, note = read_upload(uploaded.getvalue())
    return df, uploaded.name, note


def download(frame, label, filename):
    st.download_button(label, frame.to_csv().encode("utf-8-sig"), file_name=filename,
                       mime="text/csv", icon=":material/download:", on_click="ignore")


def overview(series, name):
    start, end = series.index[[0, -1]]
    st.html(f'<div class="meta"><span>{escape(name)}</span> {start:%Y-%m-%d %H:%M}　至　{end:%Y-%m-%d %H:%M}</div>')
    peak = series.idxmax()
    cards = [
        ("小时记录", f"{len(series):,}", "条", f"有效记录 {series.count():,} 条", "M4 5h16v14H4z M4 10h16 M9 10v9 M4 14.5h16"),
        ("平均负荷", f"{series.mean():.2f}", "kW", "全时段有效小时均值", "M2 12h5l3-8 4 16 3-8h5"),
        ("峰值负荷", f"{series.max():.2f}", "kW", f"{peak:%Y-%m-%d %H:%M}", "M3 18l7-7 4 4 7-9 M14 6h7v7"),
        ("负荷缺失率", f"{series.isna().mean()*100:.2f}", "%", f"缺失 {series.isna().sum():,} 小时", "M10 3a9 9 0 1 0 11 11H10z M14 3v7h7a8 8 0 0 0-7-7z"),
    ]
    markup = ""
    for label, value, unit, detail, path in cards:
        markup += f'''<div class="kpi"><div class="kpi-name">{label}
          <i aria-hidden="true" style="--symbol:url('data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linejoin=%22round%22 stroke-linecap=%22round%22%3E%3Cpath d=%22{path}%22/%3E%3C/svg%3E')"></i></div>
          <div class="reading">{value} <small>{unit}</small></div><div class="detail">{detail}</div></div>'''
    st.html(f'<div class="kpis">{markup}</div>')


def chart_header(title, key):
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.markdown(f"**{title}**　(kW)")
        return st.segmented_control("截至数据末尾的展示范围", ["24 小时", "7 天", "30 天", "全部"],
                                    key=key, default="7 天", required=True, label_visibility="collapsed")


def history(series):
    with st.container(border=True, key="panel-history"):
        period = chart_header("负荷变化趋势", "history_range")
        data = charts.window(series, period)
        label = "逐小时负荷"
        daily = period == "全部" and not st.toggle("查看全时段逐小时记录")
        if daily:
            data = data.resample("D").mean()
            label = "日平均负荷"
        if data.count():
            st.html(f'''<div class="legend"><span>{label}</span><span>区间均值 {data.mean():.2f} kW</span>
                  <time>{data.index[0]:%Y-%m-%d} 至 {data.index[-1]:%Y-%m-%d}</time></div>''')
        charts.history(data, daily)
    st.html('<div class="section">全时段用电规律</div>')
    charts.patterns(series)


def metrics(frame, scores, n_train, excluded, horizon, source):
    best = min(scores, key=lambda name: scores[name]["MAE_kw"])
    with st.container(border=True, key="panel-scores"):
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
            st.markdown(f"**测试集表现**　·　提前 {horizon} 小时")
            filename = f"predictions_{source}_{horizon}h.csv" if source in CHINA_HOMES else "predictions.csv"
            download(frame, "导出预测 CSV", filename)
        st.caption(f"训练 {n_train:,} 条　·　测试 {len(frame):,} 条　·　目标时段 {frame.index[0]:%Y-%m-%d %H:%M} 至 {frame.index[-1]:%Y-%m-%d %H:%M}")
        if excluded:
            st.caption(f"为避免使用当时尚未观测到的负荷，已排除训练末尾 {excluded} 条记录。")
        order = sorted(scores, key=lambda name: scores[name]["MAE_kw"])
        table = metrics_to_frame({k: scores[k] for k in order}).drop(columns="样本数")
        st.html('<div class="scores">' + table.to_html(index=False, border=0, na_rep="—", formatters={
            "MAE (kW)": "{:.4f}".format, "RMSE (kW)": "{:.4f}".format,
            "MAPE (%)": "{:.2f}".format, "R²": "{:.4f}".format,
        }) + '</div>')
        note = f"{best}的平均绝对误差为 {scores[best]['MAE_kw']:.4f} kW"
        if best != "持久化" and "持久化" in scores:
            base = scores["持久化"]["MAE_kw"]
            if base > scores[best]["MAE_kw"]:
                note += f"，较持久化基线降低 {1 - scores[best]['MAE_kw'] / base:.1%}"
        st.markdown(note + "。")
        coverage = scores[best]["MAPE_样本占比"]
        if coverage < 1:
            st.caption(f"MAPE 仅使用实测绝对值大于 0.05 kW 的样本，覆盖率 {coverage:.1%}。无有效值时显示横线。")
    with st.container(border=True, key="panel-prediction"):
        period = chart_header("实测与预测", "test_range")
        if len(scores) > 1:
            st.caption("默认显示实测值和 MAE 最低的模型。点击图例可显示或隐藏其他曲线。")
        charts.predictions(frame, period, best)


def methods(horizon, has_sub, source):
    with st.container(border=True, key="panel-methods"):
        st.markdown("**数据与用途**")
        if source in CHINA_HOMES:
            st.write(f"本次使用中国匿名住户 {source} 的电表记录。数据按北京时间整点采集，正值表示从电网购电，负值表示向电网反送电。")
            st.write("三户样本均标记为普通用电用户，原数据未匹配到光伏安装记录。每次仅使用所选住户的历史数据，结果仅反映该户在测试时段的表现。")
            st.markdown("数据来自 Yan 等人（2026）的[中国家庭智能电表数据集](https://doi.org/10.6084/m9.figshare.32813615.v1)，按 CC BY 4.0 署名，已提取三户整点记录。")
            download(read_demo(source, CHINA_CSV.stat().st_mtime_ns), "下载该户小时记录", f"{source}.csv")
        elif source == "UCI":
            st.write("内置数据来自 UCI 法国 Sceaux 一户住宅。结论仅适用于这份家庭用电样本。")
        else:
            st.write("本次分析使用上传的 CSV，请确认负荷列表示有功功率，单位为 kW。")
        st.write("本项目用于教学与流程验证，应用到区域电网或实际调度需要独立验证。缺失小时保留为空，训练时移除特征或目标缺失的样本。")
        st.markdown(f"**提前 {horizon} 小时的滚动预测**")
        st.write(f"在每个时刻 t，利用截至 t 的实测数据，预测 t + {horizon} 小时的一个值。下一次预测会更新实测历史。连续 24 小时递推预测尚未验证。")
        st.write("持久化使用当前负荷，昨日同刻使用预测目标前 24 小时的负荷。提前 24 小时时两者相同。")
        st.write("线性回归和随机森林使用日历、历史负荷、变化量和滚动统计。" + ("已加入厨房、洗衣房和热水器与空调分表。" if has_sub else "当前仅使用住户电表和时间信息。"))
        st.markdown("**如何读指标**")
        st.write("MAE 表示平均相差多少千瓦，RMSE 对大误差更敏感，二者越低越好。MAPE 只计入实测绝对值大于 0.05 kW 的样本。R² 越接近 1 越好，负值表示比直接使用测试集均值的误差更大。")
        st.caption("测试集用于比较已选模型。反复根据测试结果调参会影响评估可信度，正式选型请使用独立验证集。")


def main():
    st.set_page_config(page_title="家庭用电负荷预测", page_icon=":material/electric_bolt:", layout="wide")
    st.html(ROOT / "src" / "dashboard.css")
    source, upload, horizon, ratio, selected, trees, run = sidebar()
    st.html('<div class="heading"><h1>家庭用电负荷预测</h1><span>学习与验证原型</span></div>')
    try:
        df, name, note = load_data(source, upload)
    except (ValueError, OSError, pd.errors.ParserError) as exc:
        st.error(f"读取数据失败，请检查文件。{exc}")
        st.stop()
    if df.empty or TARGET not in df or df[TARGET].count() == 0:
        st.error("没有有效负荷记录，请检查数据文件。")
        st.stop()
    overview(df[TARGET], name)
    has_sub = all(col in df for col in SUB_METERING)
    if note:
        st.caption(note + (" 使用三路分表。" if has_sub else " 仅使用总表。"))
    key = build_cache_key(df, horizon=horizon, train_ratio=ratio, model_keys=selected,
                          n_estimators=trees, use_sub_metering=has_sub)
    if run:
        st.session_state.page = PAGES[1]
        st.session_state.pop("evaluation", None)
        try:
            with st.spinner("正在按时间划分样本并评估模型…", show_time=True):
                result = run_training(df, key, horizon, ratio, selected, trees)
                st.session_state.evaluation = (key, result)
        except ValueError as exc:
            st.error(f"无法完成评估。{exc}")
    tabs = st.tabs(PAGES, key="page", on_change="rerun")
    saved_key, result = st.session_state.get("evaluation", (None, None))
    if tabs[0].open:
        with tabs[0]:
            history(df[TARGET])
    elif tabs[3].open:
        with tabs[3]:
            methods(horizon, has_sub, source)
    else:
        with tabs[1] if tabs[1].open else tabs[2]:
            if tabs[2].open and "forest" not in selected:
                st.info("勾选随机森林并运行评估，即可查看前 15 项特征的重要性。")
            elif saved_key != key:
                if not run:
                    st.info("请在侧栏选择模型并点击「运行评估」，生成当前数据和参数对应的结果。")
            else:
                frame, scores, importance, n_train, excluded = result
                if tabs[1].open:
                    metrics(frame, scores, n_train, excluded, horizon, source)
                else:
                    with st.container(border=True, key="panel-importance"):
                        st.markdown("**随机森林特征重要性 · 前 15 项**")
                        st.caption("占比反映各特征在树节点上的不纯度下降贡献。lag_1 是当前小时负荷，lag_24 是 23 小时前的负荷。")
                        charts.importance(importance)


if __name__ == "__main__":
    main()
