# -*- coding: utf-8 -*-
"""平台级图表（Plotly）。"""
from __future__ import annotations

import pandas as pd

from ..data.schema import cn_name


def iv_bar_plotly(feature_iv: pd.Series, top_n: int = 15):
    """IV 值横向条形图。"""
    import plotly.graph_objects as go

    s = feature_iv.sort_values(ascending=False).head(top_n).iloc[::-1]
    labels = [cn_name(f) for f in s.index]
    colors = [
        "#C0392B" if v >= 0.1 else ("#E67E22" if v >= 0.02 else "#7F8C8D")
        for v in s.values
    ]
    fig = go.Figure(go.Bar(x=s.values, y=labels, orientation="h", marker_color=colors))
    fig.update_layout(
        title="变量信息值 IV（>0.1 强预测力，0.02~0.1 中等，<0.02 弱）",
        xaxis_title="IV 值",
        height=460,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def score_distribution_plotly(scores: pd.Series, labels: pd.Series | None = None):
    """评分分布直方图（可按是否违约分色）。"""
    import plotly.graph_objects as go

    fig = go.Figure()
    if labels is not None:
        for val, name, color in [(0, "未违约", "#2ECC71"), (1, "违约", "#E74C3C")]:
            part = scores[labels == val]
            fig.add_trace(
                go.Histogram(x=part, name=name, marker_color=color, opacity=0.65, nbinsx=40)
            )
        barmode = "overlay"
    else:
        fig.add_trace(go.Histogram(x=scores, name="评分", marker_color="#4C72B0", nbinsx=40))
        barmode = None
    fig.update_layout(
        title="信用评分分布",
        xaxis_title="信用评分",
        yaxis_title="客户数",
        barmode=barmode,
        height=420,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def kline_chart(ind: pd.DataFrame):
    """K 线 + 均线图。"""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=ind["date"],
            open=ind["open"],
            high=ind["high"],
            low=ind["low"],
            close=ind["close"],
            name="K线",
        )
    )
    for ma, color in [("ma5", "#F39C12"), ("ma20", "#2980B9"), ("ma60", "#8E44AD")]:
        if ma in ind.columns:
            fig.add_trace(
                go.Scatter(
                    x=ind["date"], y=ind[ma], name=ma.upper(), line=dict(width=1.2, color=color)
                )
            )
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=480,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


def factor_bar(score: dict):
    """个股因子得分条形图。"""
    import plotly.graph_objects as go

    names = list(score["factors"].keys())
    vals = list(score["factors"].values())
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color="#27AE60",
            text=vals,
            textposition="outside",
        )
    )
    fig.update_layout(
        xaxis=dict(range=[0, 100]),
        height=300,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    return fig


def indicator_chart(ind: pd.DataFrame):
    """RSI + MACD 子图。"""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.4, 0.6],
        vertical_spacing=0.06,
        subplot_titles=("RSI(14)", "MACD(12,26,9)"),
    )
    fig.add_trace(
        go.Scatter(x=ind["date"], y=ind["rsi14"], name="RSI14", line=dict(color="#8E44AD")),
        row=1,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dot", line_color="red", row=1, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="green", row=1, col=1)
    fig.add_trace(
        go.Scatter(x=ind["date"], y=ind["macd_dif"], name="DIF", line=dict(color="#2980B9")),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=ind["date"], y=ind["macd_dea"], name="DEA", line=dict(color="#E67E22")),
        row=2,
        col=1,
    )
    colors = ["#E74C3C" if v >= 0 else "#2ECC71" for v in ind["macd_hist"]]
    fig.add_trace(
        go.Bar(x=ind["date"], y=ind["macd_hist"], name="MACD柱", marker_color=colors, opacity=0.55),
        row=2,
        col=1,
    )
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def nav_chart(nav_df: pd.DataFrame):
    """回测净值曲线对比。"""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=nav_df["date"],
            y=nav_df["策略"],
            name="双均线策略",
            line=dict(color="#E67E22", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=nav_df["date"],
            y=nav_df["买入持有"],
            name="买入持有",
            line=dict(color="#7F8C8D", width=2, dash="dash"),
        )
    )
    fig.update_layout(
        height=400, yaxis_title="净值（初始 10 万）", margin=dict(l=10, r=10, t=30, b=10)
    )
    return fig
