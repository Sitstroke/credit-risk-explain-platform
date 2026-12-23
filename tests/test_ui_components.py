# -*- coding: utf-8 -*-
from __future__ import annotations

import plotly.graph_objects as go

from creditrisk.ui import components as ui
from creditrisk.ui.assets import (
    asset_path,
    icon,
    pipeline_svg,
    texture_data_uri,
)
from creditrisk.ui.theme import theme_css
from creditrisk.viz.style import apply_plotly_theme


def test_gauge_svg_levels_and_labels():
    reject = ui.score_gauge_svg(512, 650, 550, "reject")
    assert reject.startswith("<svg") and "512" in reject
    assert "#d70015" in reject
    assert "650" in reject and "550" in reject
    passed = ui.score_gauge_svg(661, 650, 550, "pass")
    assert "#1e7e34" in passed
    review = ui.score_gauge_svg(600, 650, 550, "review")
    assert "#b25000" in review


def test_escape_helpers():
    assert ui._esc("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"


def test_icons_and_assets_exist():
    svg = icon("shield-check", size=16)
    assert svg.startswith("<svg") and 'width="16"' in svg
    assert 'stroke-width="1.9"' in svg
    assert asset_path("hero/pipeline.svg").exists()
    assert asset_path("hero/market.svg").exists()
    assert pipeline_svg().startswith("<svg")
    from creditrisk.ui.assets import market_svg

    assert market_svg().startswith("<svg")
    assert asset_path("brand/logo.svg").exists()
    assert asset_path("brand/logo-lockup.svg").exists()
    assert asset_path("brand/favicon.png").exists()
    assert asset_path("textures/paper-fibers.png").exists()
    assert texture_data_uri().startswith("data:image/png;base64,")
    credits = asset_path("CREDITS.md").read_text(encoding="utf-8")
    assert "Lucide" in credits and "Transparent Textures" in credits


def test_theme_css_injects_texture_and_motion_guard():
    css = theme_css()
    assert "data:image/png;base64," in css
    assert "prefers-reduced-motion" in css
    assert "--cr-primary: #0071e3" in css


def test_plotly_theme():
    fig = go.Figure(go.Bar(x=[1], y=[1]))
    apply_plotly_theme(fig, height=300, title="t")
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig.layout.font.color == "#1d1d1f"
    assert fig.layout.colorway[0] == "#0071e3"
    assert fig.layout.height == 300
