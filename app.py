# -*- coding: utf-8 -*-
"""风控决策解释平台 —— Streamlit 入口（页面注册、主题与全局侧边栏）。

启动方式（在项目根目录执行）：
    streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:  # 未执行 pip install -e . 时也能直接启动
    sys.path.insert(0, str(SRC))

import streamlit as st  # noqa: E402

from creditrisk.ui.assets import favicon_path, logo_lockup_path, logo_mark_path  # noqa: E402
from creditrisk.ui.controls import render_model_params  # noqa: E402
from creditrisk.ui.theme import inject_theme  # noqa: E402
from creditrisk.viz.fonts import set_chinese_font  # noqa: E402

st.set_page_config(
    page_title="风控决策解释平台",
    page_icon=favicon_path(),
    layout="wide",
    initial_sidebar_state="auto",
)
set_chinese_font()
inject_theme()
st.logo(logo_lockup_path(), icon_image=logo_mark_path(), size="large")

PAGES_DIR = "src/creditrisk/ui/pages"
pages = [
    st.Page(
        f"{PAGES_DIR}/overview.py",
        title="数据概览",
        icon=":material/space_dashboard:",
        url_path="overview",
        default=True,
    ),
    st.Page(
        f"{PAGES_DIR}/scorecard.py",
        title="评分卡构建",
        icon=":material/layers:",
        url_path="scorecard",
    ),
    st.Page(
        f"{PAGES_DIR}/global_explain.py",
        title="全局解释",
        icon=":material/insights:",
        url_path="global_explain",
    ),
    st.Page(
        f"{PAGES_DIR}/local_explain.py",
        title="单客户审批",
        icon=":material/person_search:",
        url_path="local_explain",
    ),
    st.Page(
        f"{PAGES_DIR}/astock.py",
        title="A 股量化",
        icon=":material/candlestick_chart:",
        url_path="astock",
    ),
]

pg = st.navigation(pages)
render_model_params()
pg.run()
