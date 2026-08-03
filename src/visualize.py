# -*- coding: utf-8 -*-
"""可视化辅助模块：中文字体设置 + 平台级图表。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # 无 GUI 环境下安全绘图
import matplotlib.pyplot as plt

# 中文字体（Windows 优先，其次通用）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def set_chinese_font() -> None:
    """确保中文字体已生效（供外部调用）。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False


def iv_bar_plotly(feature_iv: "pd.Series", top_n: int = 15):
    """IV 值横向条形图（plotly 交互式）。"""
    import plotly.graph_objects as go

    s = feature_iv.sort_values(ascending=False).head(top_n).iloc[::-1]
    from data_loader import cn_name

    labels = [cn_name(f) for f in s.index]
    colors = ["#C0392B" if v >= 0.1 else ("#E67E22" if v >= 0.02 else "#7F8C8D") for v in s.values]
    fig = go.Figure(
        go.Bar(x=s.values, y=labels, orientation="h", marker_color=colors)
    )
    fig.update_layout(
        title="变量信息值 IV（>0.1 强预测力，0.02~0.1 中等，<0.02 弱）",
        xaxis_title="IV 值",
        height=460,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def score_distribution_plotly(scores: "pd.Series", labels: "pd.Series | None" = None):
    """评分分布直方图（按是否违约分色）。"""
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
