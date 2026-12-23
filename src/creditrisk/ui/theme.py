# -*- coding: utf-8 -*-
"""全局样式注入：把 theme.css 与本地纸纹贴图一起注入 Streamlit 页面。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import streamlit as st

from .assets import texture_data_uri

_THEME_CSS = Path(__file__).with_name("theme.css")


@lru_cache(maxsize=1)
def theme_css() -> str:
    css = _THEME_CSS.read_text(encoding="utf-8")
    return css.replace("__CR_PAPER__", f'url("{texture_data_uri()}")')


def inject_theme() -> None:
    """每次 rerun 注入一次全局样式（样式很小，开销可忽略）。"""
    st.markdown(f"<style>{theme_css()}</style>", unsafe_allow_html=True)
