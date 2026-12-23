# -*- coding: utf-8 -*-
"""平台级图表（Plotly，统一 Apple 设计风格）。"""
from __future__ import annotations

import pandas as pd

from ..data.schema import cn_name
from .style import (
    AXIS_LINE,
    CYAN,
    FAINT,
    GREEN,
    MUTED,
    ORANGE,
    PRIMARY,
    RED,
    VIOLET,
    apply_plotly_theme,
)


def iv_bar_plotly(feature_iv: pd.Series, top_n: int = 15):
    """IV 横向棒棒糖图（>0.1 强预测力，0.02~0.1 中等，<0.02 弱）。"""
    import plotly.graph_objects as go

    s = feature_iv.sort_values(ascending=False).head(top_n).iloc[::-1]
    labels = [cn_name(f) for f in s.index]
    vals = [float(v) for v in s.values]
    colors = [
        PRIMARY if v >= 0.1 else (CYAN if v >= 0.02 else "#b8c4d6") for v in vals
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            width=0.14,
            marker=dict(color=colors),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=vals,
            y=labels,
            mode="markers",
            marker=dict(size=11, color=colors, line=dict(color="#ffffff", width=2)),
            hovertemplate="%{y}<br>IV = %{x:.4f}<extra></extra>",
            showlegend=False,
        )
    )
    apply_plotly_theme(
        fig,
        height=460,
        showlegend=False,
        title="变量信息值 IV（>0.1 强预测力，0.02~0.1 中等，<0.02 弱）",
        margin=dict(l=8, r=22, t=52, b=8),
    )
    fig.update_xaxes(title_text="IV 值")
    return fig


def score_distribution_plotly(
    scores: pd.Series,
    labels: pd.Series | None = None,
    *,
    thresholds: tuple[float, float] | None = None,
):
    """评分分布直方图（可按是否违约分色，标出均值与落入范围内的阈值线）。"""
    import plotly.graph_objects as go

    fig = go.Figure()
    if labels is not None:
        for val, name, color in [(0, "未违约", PRIMARY), (1, "违约", RED)]:
            part = scores[labels == val]
            fig.add_trace(
                go.Histogram(
                    x=part,
                    name=name,
                    marker=dict(color=color),
                    opacity=0.5,
                    nbinsx=40,
                )
            )
        barmode = "overlay"
    else:
        fig.add_trace(
            go.Histogram(x=scores, name="评分", marker=dict(color=PRIMARY), nbinsx=40)
        )
        barmode = None
    fig.update_layout(barmode=barmode, bargap=0.06)
    fig.update_xaxes(title_text="信用评分")
    fig.update_yaxes(title_text="客户数")
    apply_plotly_theme(fig, height=420, title="信用评分分布", showlegend=labels is not None)

    mean_value = float(pd.Series(scores).mean())
    lo, hi = float(pd.Series(scores).min()), float(pd.Series(scores).max())
    fig.add_vline(
        x=mean_value,
        line=dict(color=MUTED, width=1.2, dash="dot"),
        annotation_text=f"均值 {mean_value:.0f}",
        annotation_position="top",
        annotation_font=dict(size=11, color=MUTED),
    )
    if thresholds:
        for value, text in zip(thresholds, ("复核线", "通过线"), strict=False):
            if value is None or not (lo <= float(value) <= hi):
                continue
            fig.add_vline(
                x=float(value),
                line=dict(color=AXIS_LINE, width=1.2, dash="dash"),
                annotation_text=f"{text} {float(value):.0f}",
                annotation_position="top",
                annotation_font=dict(size=11, color=MUTED),
            )
    return fig


def kline_chart(ind: pd.DataFrame):
    """K 线 + 均线图（红涨绿跌）。"""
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
            increasing=dict(line=dict(color="#ff3b30", width=1), fillcolor="rgba(255,59,48,.45)"),
            decreasing=dict(line=dict(color=GREEN, width=1), fillcolor="rgba(52,199,89,.45)"),
        )
    )
    for ma, color in [("ma5", ORANGE), ("ma20", PRIMARY), ("ma60", VIOLET)]:
        if ma in ind.columns:
            fig.add_trace(
                go.Scatter(
                    x=ind["date"],
                    y=ind[ma],
                    name=ma.upper(),
                    line=dict(width=1.4, color=color),
                    hovertemplate="%{x|%Y-%m-%d}<br>" + ma.upper() + " = %{y:.2f}<extra></extra>",
                )
            )
    apply_plotly_theme(fig, height=480, margin=dict(l=8, r=14, t=24, b=8))
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        xaxis_title="",
        yaxis_title="价格（元）",
        hovermode="x unified",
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
            marker=dict(color=PRIMARY, cornerradius=6),
            text=[f"{v:.0f}" for v in vals],
            textposition="outside",
            textfont=dict(size=12, color=MUTED),
            hovertemplate="%{y}：%{x} 分<extra></extra>",
        )
    )
    apply_plotly_theme(fig, height=300, showlegend=False, margin=dict(l=8, r=24, t=12, b=8))
    fig.update_layout(xaxis=dict(range=[0, 108]), yaxis=dict(autorange="reversed"))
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
        vertical_spacing=0.08,
        subplot_titles=("RSI(14)", "MACD(12,26,9)"),
    )
    fig.add_trace(
        go.Scatter(x=ind["date"], y=ind["rsi14"], name="RSI14", line=dict(color=VIOLET, width=1.6)),
        row=1,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dot", line_color=RED, opacity=0.6, row=1, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color=GREEN, opacity=0.6, row=1, col=1)
    fig.add_trace(
        go.Scatter(x=ind["date"], y=ind["macd_dif"], name="DIF", line=dict(color=PRIMARY, width=1.6)),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=ind["date"], y=ind["macd_dea"], name="DEA", line=dict(color=ORANGE, width=1.6)),
        row=2,
        col=1,
    )
    colors = [RED if v >= 0 else GREEN for v in ind["macd_hist"]]
    fig.add_trace(
        go.Bar(x=ind["date"], y=ind["macd_hist"], name="MACD柱", marker_color=colors, opacity=0.45),
        row=2,
        col=1,
    )
    apply_plotly_theme(fig, height=520, margin=dict(l=8, r=14, t=48, b=8))
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_layout(hovermode="x unified")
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
            line=dict(color=PRIMARY, width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=nav_df["date"],
            y=nav_df["买入持有"],
            name="买入持有",
            line=dict(color=FAINT, width=1.8, dash="dash"),
        )
    )
    apply_plotly_theme(fig, height=400, margin=dict(l=8, r=14, t=36, b=8))
    fig.update_yaxes(title_text="净值（初始 10 万）")
    fig.update_layout(hovermode="x unified")
    return fig
