# -*- coding: utf-8 -*-
"""全局侧边栏：模型参数与当前审批口径。"""
from __future__ import annotations

import streamlit as st

from ..decision import DecisionPolicy
from ..scorecard.model import ScorecardParams, ScoreScale

PARAM_KEYS = (
    "param_n_bins",
    "param_base_points",
    "param_target_odds",
    "param_pdo",
    "param_min_iv",
)


def _reset_params() -> None:
    for key in PARAM_KEYS:
        st.session_state.pop(key, None)
    st.rerun()


def _label(text: str) -> None:
    st.sidebar.markdown(f'<div class="cr-side-label">{text}</div>', unsafe_allow_html=True)


def render_model_params() -> ScorecardParams:
    """渲染模型参数侧边栏：分箱/筛选、评分刻度、实时审批口径与重置。"""
    _label("决策配置")
    n_bins = st.sidebar.slider("分箱数", 4, 10, 6, key="param_n_bins")
    min_iv = st.sidebar.slider("最小 IV", 0.0, 0.1, 0.02, 0.01, key="param_min_iv")

    _label("评分刻度")
    base_points = st.sidebar.number_input(
        "基准分", min_value=300, max_value=800, value=600, step=10, key="param_base_points"
    )
    target_odds = st.sidebar.number_input(
        "基准 odds(好:坏)", min_value=10, max_value=200, value=50, step=1, key="param_target_odds"
    )
    pdo = st.sidebar.number_input(
        "PDO(每翻倍加分)", min_value=10, max_value=50, value=20, step=1, key="param_pdo"
    )

    params = ScorecardParams(
        n_bins=int(n_bins),
        base_points=float(base_points),
        target_odds=float(target_odds),
        pdo=float(pdo),
        min_iv=round(float(min_iv), 4),
    )
    st.session_state["scorecard_params"] = params

    # 当前刻度下的审批口径（与单客户页共用同一策略）
    policy = DecisionPolicy.from_reference_scores()
    thresholds = policy.score_thresholds(
        ScoreScale(params.base_points, params.target_odds, params.pdo)
    )
    st.sidebar.markdown(
        '<div class="cr-side-card">'
        '<div class="cr-side-row"><span>通过线</span>'
        f"<span>≥ {thresholds.pass_score:.0f} 分</span></div>"
        '<div class="cr-side-row"><span>复核线</span>'
        f"<span>≥ {thresholds.review_score:.0f} 分</span></div>"
        '<div class="cr-side-row"><span>通过 PD</span>'
        f"<span>≤ {policy.pass_pd:.2%}</span></div>"
        '<div class="cr-side-row"><span>复核 PD</span>'
        f"<span>≤ {policy.review_pd:.2%}</span></div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.button(
        "恢复默认参数",
        icon=":material/restart_alt:",
        key="reset_params",
        width="stretch",
        on_click=_reset_params,
    )
    st.sidebar.markdown(
        '<div class="cr-side-note">分箱、WOE/IV 与逻辑回归仅在训练集拟合；'
        "改动参数后模型自动重训并缓存。</div>",
        unsafe_allow_html=True,
    )
    return params
