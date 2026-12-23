# -*- coding: utf-8 -*-
"""全局侧边栏控件。"""
from __future__ import annotations

import streamlit as st

from ..scorecard.model import ScorecardParams


def render_model_params() -> ScorecardParams:
    """渲染模型参数侧边栏，并把冻结参数写入 session_state。"""
    st.sidebar.title("🏦 风控决策解释平台")
    st.sidebar.caption("信用评分卡 + SHAP 可解释分析")
    st.sidebar.subheader("模型参数")

    n_bins = st.sidebar.slider("分箱数", 4, 10, 6, key="param_n_bins")
    base_points = st.sidebar.number_input(
        "基准分", min_value=300, max_value=800, value=600, step=10, key="param_base_points"
    )
    target_odds = st.sidebar.number_input(
        "基准 odds(好:坏)", min_value=10, max_value=200, value=50, step=1, key="param_target_odds"
    )
    pdo = st.sidebar.number_input(
        "PDO(每翻倍加分)", min_value=10, max_value=50, value=20, step=1, key="param_pdo"
    )
    min_iv = st.sidebar.slider("最小 IV", 0.0, 0.1, 0.02, 0.01, key="param_min_iv")

    params = ScorecardParams(
        n_bins=int(n_bins),
        base_points=float(base_points),
        target_odds=float(target_odds),
        pdo=float(pdo),
        min_iv=round(float(min_iv), 4),
    )
    st.session_state["scorecard_params"] = params
    st.sidebar.caption("改动参数后模型将自动重新训练并缓存。")
    st.sidebar.markdown("---")
    st.sidebar.caption("技术栈：Python · scikit-learn · SHAP · Streamlit")
    return params
