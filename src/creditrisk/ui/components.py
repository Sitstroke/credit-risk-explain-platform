# -*- coding: utf-8 -*-
"""界面组件：页头、指标卡、提示条、评分弧、影响表、原因卡。

全部输出为受控 HTML（动态文本经 html.escape），不依赖前端脚本。
"""
from __future__ import annotations

import html
import math
from typing import Iterable, Sequence

import streamlit as st

from .assets import icon, market_svg, pipeline_svg

_LOGO = '<svg class="cr-mini-logo" width="16" height="16" viewBox="0 0 64 64" aria-hidden="true">' \
    '<rect width="64" height="64" rx="16" fill="currentColor"/>' \
    '<rect x="16" y="36" width="8" height="14" rx="4" fill="#fff"/>' \
    '<rect x="28" y="28" width="8" height="22" rx="4" fill="#fff"/>' \
    '<rect x="40" y="19" width="8" height="31" rx="4" fill="#fff"/>' \
    "</svg>"


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _chips(meta: Iterable[tuple] | None) -> str:
    if not meta:
        return ""
    out = []
    for item in meta:
        text = item[0]
        tone = item[1] if len(item) > 1 and item[1] else ""
        icon_name = item[2] if len(item) > 2 and item[2] else None
        cls = f"cr-chip cr-chip--{tone}" if tone else "cr-chip"
        ic = icon(icon_name, size=13) if icon_name else ""
        out.append(f'<span class="{cls}">{ic}<span>{_esc(text)}</span></span>')
    return f'<div class="cr-meta">{"".join(out)}</div>'


def page_header(
    eyebrow: str,
    title: str,
    subtitle: str,
    *,
    meta: Sequence[tuple] | None = None,
    art: str | None = "pipeline",
) -> None:
    """页面顶部横幅：眉题、大标题、说明、chips 与右侧插画。"""
    art_html = ""
    if art == "pipeline":
        art_html = f'<div class="cr-hero-art">{pipeline_svg()}</div>'
    elif art == "market":
        art_html = f'<div class="cr-hero-art">{market_svg()}</div>'
    elif art:
        art_html = f'<div class="cr-hero-art">{art}</div>'
    markup = (
        '<section class="cr-hero">'
        '<div class="cr-hero-main">'
        f'<div class="cr-kicker">{_esc(eyebrow)}</div>'
        f'<h1 class="cr-title">{_esc(title)}</h1>'
        f'<p class="cr-subtitle">{_esc(subtitle)}</p>'
        f"{_chips(meta)}"
        "</div>"
        f"{art_html}"
        "</section>"
    )
    st.markdown(markup, unsafe_allow_html=True)


def section_header(title: str, caption: str = "", aside: str = "") -> None:
    """区块标题（左侧标题 + 右侧说明）。"""
    right = aside or caption
    aside_html = f"<p>{_esc(right)}</p>" if right else ""
    st.markdown(
        f'<div class="cr-section"><h2>{_esc(title)}</h2>{aside_html}</div>',
        unsafe_allow_html=True,
    )


def card_head(title: str, sub: str = "") -> None:
    """卡片内标题（左标题 + 右侧说明）。"""
    sub_html = f"<p>{_esc(sub)}</p>" if sub else ""
    st.markdown(
        f'<div class="cr-card-head"><h3>{_esc(title)}</h3>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def kv_rows(items: Sequence[tuple[str, str]]) -> None:
    """键值行列表（评分刻度、A 股评分等）。"""
    rows = "".join(
        f'<div class="cr-kv-row"><span>{_esc(k)}</span><span>{_esc(v)}</span></div>'
        for k, v in items
    )
    st.markdown(f'<div class="cr-kv">{rows}</div>', unsafe_allow_html=True)


def formula(text: str) -> None:
    """公式小色块。"""
    st.markdown(f'<div class="cr-formula">{_esc(text)}</div>', unsafe_allow_html=True)


def metric_cards(items: Sequence[dict], *, columns: int = 4) -> None:
    """指标卡网格。item: label / value / hint? / icon? / tone?"""
    cards = []
    for i, item in enumerate(items):
        tone = _esc(item.get("tone", "neutral"))
        ic = icon(item["icon"]) if item.get("icon") else ""
        hint = f'<span class="cr-metric-hint">{_esc(item["hint"])}</span>' if item.get("hint") else ""
        cards.append(
            f'<div class="cr-metric" data-tone="{tone}" style="--i:{i}">'
            '<div class="cr-metric-top">'
            f'<span class="cr-metric-label">{_esc(item["label"])}</span>'
            f'<span class="cr-metric-icon">{ic}</span>'
            "</div>"
            f'<span class="cr-metric-value">{_esc(item["value"])}</span>'
            f"{hint}"
            "</div>"
        )
    grid_cls = "cr-metrics cr-metrics--3" if columns == 3 else "cr-metrics"
    st.markdown(f'<div class="{grid_cls}">{"".join(cards)}</div>', unsafe_allow_html=True)


def callout(
    tone: str,
    title: str,
    body: str,
    *,
    icon_name: str | None = None,
    index: int = 0,
) -> None:
    """提示条：tone = info | success | warning | danger。"""
    default_icon = {
        "info": "info",
        "success": "circle-check",
        "warning": "triangle-alert",
        "danger": "circle-x",
    }.get(tone, "info")
    cls = "cr-callout" if tone in ("info", "") else f"cr-callout cr-callout--{tone}"
    title_html = f'<span class="cr-callout-title">{_esc(title)}</span> ' if title else ""
    st.markdown(
        f'<div class="{cls}" style="--i:{index}">{icon(icon_name or default_icon)}'
        f"<div>{title_html}{_esc(body)}</div></div>",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ 评分弧
def _polar(cx: float, cy: float, r: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    return cx + r * math.cos(rad), cy - r * math.sin(rad)


def _arc(cx: float, cy: float, r: float, t1: float, t2: float) -> str:
    """t∈[0,1] 映射到 210°→−30° 的圆弧（SVG 顺时针 sweep=1）。"""
    a1 = 210.0 - 240.0 * t1
    a2 = 210.0 - 240.0 * t2
    x1, y1 = _polar(cx, cy, r, a1)
    x2, y2 = _polar(cx, cy, r, a2)
    large = 1 if abs(a2 - a1) > 180 else 0
    return f"M {x1:.2f} {y1:.2f} A {r:.2f} {r:.2f} 0 {large} 1 {x2:.2f} {y2:.2f}"


def score_gauge_svg(score: float, pass_score: float, review_score: float, level: str) -> str:
    """信用评分弧：三段区间 + 阈值刻度 + 指针 + 居中分数。"""
    cx, cy, r = 160.0, 170.0, 110.0
    span = max(float(pass_score) - float(review_score), 1.0)
    lo = float(review_score) - 1.5 * span
    hi = float(pass_score) + 0.5 * span
    t_review = min(max((float(review_score) - lo) / (hi - lo), 0.0), 1.0)
    t_pass = min(max((float(pass_score) - lo) / (hi - lo), 0.0), 1.0)
    t = min(max((float(score) - lo) / (hi - lo), 0.0), 1.0)

    level_color = {
        "pass": "#1e7e34",
        "review": "#b25000",
        "reject": "#d70015",
    }.get(level, "#424245")

    track = (
        f'<path d="{_arc(cx, cy, r, 0.0, 1.0)}" fill="none" stroke="#f1f1f4" '
        'stroke-width="16" stroke-linecap="round"/>'
    )
    zones = (
        f'<path d="{_arc(cx, cy, r, 0.0, t_review)}" fill="none" stroke="#f3c2c6" '
        'stroke-width="10" stroke-linecap="butt"/>'
        f'<path d="{_arc(cx, cy, r, t_review, t_pass)}" fill="none" stroke="#f6d7ae" '
        'stroke-width="10" stroke-linecap="butt"/>'
        f'<path d="{_arc(cx, cy, r, t_pass, 1.0)}" fill="none" stroke="#b9dfc3" '
        'stroke-width="10" stroke-linecap="butt"/>'
    )
    ticks = []
    for tv, label in ((t_review, f"{review_score:.0f}"), (t_pass, f"{pass_score:.0f}")):
        deg = 210.0 - 240.0 * tv
        x1, y1 = _polar(cx, cy, r - 12, deg)
        x2, y2 = _polar(cx, cy, r + 12, deg)
        lx, ly = _polar(cx, cy, r + 26, deg)
        ticks.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            'stroke="#424245" stroke-width="1.6" stroke-linecap="round"/>'
            f'<text x="{lx:.2f}" y="{ly + 4:.2f}" text-anchor="middle" font-size="11" '
            f'font-weight="600" fill="#424245">{label}</text>'
        )
    needle_deg = 210.0 - 240.0 * t
    nx, ny = _polar(cx, cy, r - 20, needle_deg)
    bz1 = _polar(cx, cy, 7, needle_deg + 90)
    bz2 = _polar(cx, cy, 7, needle_deg - 90)
    needle = (
        f'<path d="M {bz1[0]:.2f} {bz1[1]:.2f} L {nx:.2f} {ny:.2f} L {bz2[0]:.2f} {bz2[1]:.2f} Z" '
        f'fill="{level_color}"/>'
        f'<circle cx="{cx}" cy="{cy}" r="6.5" fill="#ffffff" stroke="{level_color}" stroke-width="3"/>'
    )
    center = (
        f'<text x="{cx}" y="118" text-anchor="middle" font-size="11" letter-spacing="1.5" '
        'fill="#6e6e73">CREDIT SCORE</text>'
        f'<text x="{cx}" y="162" text-anchor="middle" font-size="46" font-weight="600" '
        f'letter-spacing="-1.5" fill="{level_color}">{float(score):.0f}</text>'
        f'<text x="{cx}" y="184" text-anchor="middle" font-size="12" fill="#6e6e73">分</text>'
    )
    label = f"信用评分 {float(score):.0f} 分"
    return (
        '<svg class="cr-gauge" viewBox="0 0 320 214" role="img" '
        f'aria-label="{_esc(label)}">'
        f"{track}{zones}{''.join(ticks)}{needle}{center}</svg>"
    )


def _mini_metrics(items: Sequence[dict]) -> str:
    cards = []
    for i, item in enumerate(items):
        hint = f'<span class="cr-metric-hint">{_esc(item["hint"])}</span>' if item.get("hint") else ""
        cards.append(
            f'<div class="cr-metric" data-tone="{_esc(item.get("tone", "neutral"))}" style="--i:{i}">'
            f'<div class="cr-metric-top"><span class="cr-metric-label">{_esc(item["label"])}</span></div>'
            f'<span class="cr-metric-value">{_esc(item["value"])}</span>{hint}</div>'
        )
    return f'<div class="cr-metrics cr-metrics--3">{"".join(cards)}</div>'


def decision_panel(
    *,
    score: float,
    pass_score: float,
    review_score: float,
    level: str,
    label: str,
    sub: str,
    metrics: Sequence[dict],
) -> None:
    """单客户结论区：左侧评分弧，右侧结论与三张指标卡。"""
    badge_icon = {
        "pass": "circle-check",
        "review": "triangle-alert",
        "reject": "circle-x",
    }.get(level, "info")
    legend = (
        '<div class="cr-gauge-legend">'
        f'<span><i style="background:#e2a0a6"></i>拒绝 &lt; {review_score:.0f}</span>'
        f'<span><i style="background:#e8bd82"></i>复核 {review_score:.0f}–{pass_score:.0f}</span>'
        f'<span><i style="background:#8fcba0"></i>通过 ≥ {pass_score:.0f}</span>'
        "</div>"
    )
    markup = (
        '<section class="cr-score-panel">'
        f'<div class="cr-gauge-wrap">{score_gauge_svg(score, pass_score, review_score, level)}{legend}</div>'
        "<div>"
        '<div class="cr-decision-head">当前审批结论</div>'
        f'<div class="cr-decision-title"><span class="cr-badge cr-badge--{_esc(level)}">'
        f"{icon(badge_icon, size=15)}{_esc(label)}</span></div>"
        f'<p class="cr-decision-sub">{_esc(sub)}</p>'
        f"{_mini_metrics(metrics)}"
        "</div>"
        "</section>"
    )
    st.markdown(markup, unsafe_allow_html=True)


# ------------------------------------------------------------------ 表格 / 原因
def impact_table(df) -> None:
    """分数分解明细：带正负影响条。df 需包含 特征 / 原始值 / 分箱 / 分数影响。"""
    if df is None or len(df) == 0:
        return
    impacts = [float(v) for v in df["分数影响"].tolist()]
    max_abs = max((abs(v) for v in impacts), default=0.0) or 1.0
    rows = []
    for (_, row), impact in zip(df.iterrows(), impacts, strict=True):
        if impact > 1e-9:
            cls, width = "is-pos", min(abs(impact) / max_abs * 100.0, 100.0)
        elif impact < -1e-9:
            cls, width = "is-neg", min(abs(impact) / max_abs * 100.0, 100.0)
        else:
            cls, width = "is-zero", 0.0
        rows.append(
            f"<tr><td>{_esc(row['特征'])}</td>"
            f"<td>{_esc(row['原始值'])}</td>"
            f"<td>{_esc(row['分箱'])}</td>"
            f'<td><div class="cr-impact-cell {cls}">'
            f'<span class="cr-impact-track"><span class="cr-impact-fill" style="--w:{width:.1f}%"></span></span>'
            f'<span class="cr-impact-value">{impact:+.1f}</span>'
            "</div></td></tr>"
        )
    table = (
        '<div class="cr-table-wrap"><table class="cr-impact-table">'
        "<thead><tr><th>特征</th><th>原始值</th><th>分箱</th><th>分数影响</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )
    st.markdown(table, unsafe_allow_html=True)


def reason_cards(items: Sequence[object]) -> None:
    """业务人员说明卡：每项含 name / display / bin_label / impact / direction。"""
    cards = []
    for i, item in enumerate(items):
        direction = getattr(item, "direction", "neutral")
        impact = float(getattr(item, "impact", 0.0))
        cls = {"favorable": "is-pos", "risk": "is-neg"}.get(direction, "is-zero")
        ic = {"favorable": "arrow-up-right", "risk": "arrow-down-right"}.get(direction, "info")
        display = getattr(item, "display", "")
        bin_label = getattr(item, "bin_label", "")
        meta = f"{display} · {bin_label}" if display != bin_label else display
        if abs(impact) < 1e-9:
            impact_text = "0.0 分"
        else:
            impact_text = f"{impact:+.1f} 分"
        cards.append(
            f'<div class="cr-reason {cls}" style="--i:{i}">'
            f'<span class="cr-reason-icon">{icon(ic, size=14)}</span>'
            '<div class="cr-reason-body">'
            f'<div class="cr-reason-name">{_esc(getattr(item, "name", ""))}</div>'
            f'<div class="cr-reason-meta">{_esc(meta)}</div>'
            "</div>"
            f'<span class="cr-reason-impact">{_esc(impact_text)}</span>'
            "</div>"
        )
    st.markdown(f'<div class="cr-reasons">{"".join(cards)}</div>', unsafe_allow_html=True)
