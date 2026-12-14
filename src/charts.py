"""用统一的单位、时间轴和颜色展示家庭负荷。"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BLUE = "#245EEB"
TEAL = "#009D91"
COLORS = {"实测负荷": "#193456", "随机森林": BLUE, "昨日同刻": "#845BC6",
          "持久化": "#E58B24", "线性回归": TEAL}


def render(fig, height=305):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=4, r=12, t=12, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Microsoft YaHei, sans-serif", size=12, color="#576B85"),
        hovermode=fig.layout.hovermode or "x unified", hoverlabel=dict(bgcolor="white", font_size=13),
        legend=dict(orientation="h", y=1.04, yanchor="bottom", x=0, font_size=12),
    )
    fig.update_yaxes(gridcolor="#E6ECF5", zeroline=False, rangemode="tozero", automargin=True, nticks=6)
    fig.update_xaxes(showgrid=False, automargin=True, tickangle=0)
    st.plotly_chart(fig, theme=None, width="stretch", config={
        "displaylogo": False, "scrollZoom": False,
        "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
    })


def window(data, period):
    """只向浏览器发送选中的时间段。最后 7 天即最后 168 个小时。"""
    hours = {"24 小时": 24, "7 天": 168, "30 天": 720}
    if period == "全部":
        return data
    return data.loc[data.index > data.index[-1] - pd.Timedelta(hours=hours[period])]


def time_axis(fig, data):
    days = (data.index[-1] - data.index[0]).days
    fmt = "%H:%M" if days < 1 else "%m/%d" if days < 90 else "%Y/%m"
    fig.update_xaxes(tickformat=fmt, hoverformat="%Y-%m-%d %H:%M", nticks=8)


def history(data, daily):
    if data.count() == 0:
        st.info("这段时间缺少有效记录，请扩大时间范围。")
        return
    fig = go.Figure(go.Scatter(
        x=data.index, y=data, mode="lines", name="负荷", showlegend=False,
        line=dict(color=BLUE, width=1.4 if len(data) > 400 else 2.3),
        fill="tozeroy", fillgradient=dict(type="vertical", colorscale=[
            [0, "rgba(36,94,235,0.015)"], [1, "rgba(36,94,235,0.26)"]]),
        hovertemplate="%{y:.3f} kW<extra></extra>", connectgaps=False,
    ))
    fig.add_hline(y=data.mean(), line_dash="dot", line_width=1.5, line_color=TEAL)
    time_axis(fig, data)
    if daily:
        fig.update_xaxes(hoverformat="%Y-%m-%d")
    render(fig)


def patterns(series):
    with st.container(horizontal=True, gap="small", key="patterns"):
        for by_hour, label in [(True, "各时段平均负荷"), (False, "一周平均负荷分布")]:
            with st.container(border=True, key="panel-hour" if by_hour else "panel-week"):
                st.markdown(f"**{label}**　(kW)")
                if by_hour:
                    means = series.groupby(series.index.hour).mean().reindex(range(24))
                    fig = go.Figure(go.Bar(x=means.index, y=means, marker_color=BLUE,
                        hovertemplate="%{y:.3f} kW<extra></extra>"))
                    fig.update_xaxes(tickvals=list(range(0, 24, 4)),
                                     ticktext=[f"{h:02d}:00" for h in range(0, 24, 4)],
                                     hoverformat="02d")
                else:
                    means = series.groupby(series.index.dayofweek).mean().reindex(range(7))
                    fig = go.Figure(go.Bar(x=[f"周{d}" for d in "一二三四五六日"], y=means,
                        marker_color=TEAL, width=0.56, hovertemplate="%{y:.3f} kW<extra></extra>"))
                fig.update_layout(barcornerradius=4)
                render(fig, 188)


def predictions(frame, period, best):
    data = window(frame, period).asfreq("h")  # 缺失区间断开，避免画出虚假的直线
    fig = go.Figure()
    for name, series in data.items():
        fig.add_trace(go.Scatter(
            x=data.index, y=series, name=name, mode="lines", connectgaps=False,
            visible=True if name in ("实测负荷", best) else "legendonly",
            line=dict(color=COLORS[name], width=2.2 if name == "实测负荷" else 1.7),
            hovertemplate="%{y:.3f} kW<extra></extra>",
        ))
    time_axis(fig, data)
    render(fig, 355)


def importance(scores):
    top = scores.head(15).sort_values() * 100
    fig = go.Figure(go.Bar(
        x=top.values, y=top.index, orientation="h", marker_color=BLUE,
        texttemplate="%{x:.2f}%", textposition="outside", cliponaxis=False,
        hovertemplate="%{y} · %{x:.2f}%<extra></extra>",
    ))
    fig.update_layout(hovermode="closest", barcornerradius=4)
    fig.update_xaxes(range=[0, max(top.max() * 1.28, 1)], ticksuffix="%")
    render(fig, 465)
