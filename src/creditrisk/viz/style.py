# -*- coding: utf-8 -*-
"""图表统一风格（Apple 设计系统配色）。"""
from __future__ import annotations

INK = "#1d1d1f"
MUTED = "#6e6e73"
FAINT = "#86868b"
GRID = "#ececf0"
AXIS_LINE = "#d2d2d7"
HAIRLINE = "#e8e8ed"
PRIMARY = "#0071e3"
CYAN = "#30b0c7"
INDIGO = "#5e5ce6"
ORANGE = "#ff9f0a"
GREEN = "#34c759"
RED = "#ff375f"
VIOLET = "#af52de"
GRAY = "#8e8e93"
POSITIVE = "#1e7e34"
NEGATIVE = "#d70015"
CATEGORICAL = [PRIMARY, CYAN, INDIGO, ORANGE, GREEN, RED, VIOLET, GRAY]
FONT_FAMILY = (
    '"SF Pro Text","SF Pro Display",-apple-system,"PingFang SC","HarmonyOS Sans SC",'
    '"MiSans","Microsoft YaHei",system-ui,sans-serif'
)
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def apply_plotly_theme(
    fig,
    *,
    height: int | None = None,
    showlegend: bool | None = None,
    margin: dict | None = None,
    title: str | None = None,
):
    """统一 Plotly 外观：透明底、发丝网格、统一字体与 hover。"""
    fig.update_layout(
        font=dict(family=FONT_FAMILY, size=13, color=INK),
        colorway=list(CATEGORICAL),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=margin or dict(l=10, r=14, t=42, b=10),
        hoverlabel=dict(
            bgcolor="#ffffff",
            bordercolor="#e5e5ea",
            font=dict(family=FONT_FAMILY, size=12, color=INK),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            font=dict(family=FONT_FAMILY, size=12, color=MUTED),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    if title is not None:
        fig.update_layout(
            title=dict(
                text=title,
                x=0,
                xanchor="left",
                font=dict(family=FONT_FAMILY, size=15, color=INK),
            ),
            margin=margin or dict(l=10, r=14, t=48, b=10),
        )
    fig.update_xaxes(
        gridcolor=GRID,
        zerolinecolor=AXIS_LINE,
        linecolor=HAIRLINE,
        tickfont=dict(size=12, color=MUTED),
        title_font=dict(size=12, color=MUTED),
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=GRID,
        zerolinecolor=AXIS_LINE,
        linecolor=HAIRLINE,
        tickfont=dict(size=12, color=MUTED),
        title_font=dict(size=12, color=MUTED),
        automargin=True,
    )
    if height is not None:
        fig.update_layout(height=height)
    if showlegend is not None:
        fig.update_layout(showlegend=showlegend)
    return fig
