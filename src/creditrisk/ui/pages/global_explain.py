# -*- coding: utf-8 -*-
"""页面：全局解释（SHAP）。"""
from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from creditrisk.ui import components as ui
from creditrisk.ui.state import get_bundle_or_none, get_global_shap


def render() -> None:
    ui.page_header(
        "EXPLAINABILITY",
        "全局解释",
        "SHAP 把 ln(odds) 上的预测拆到每个特征；分数影响 = −factor × SHAP，正分推高信用分、负分拉低信用分。",
        meta=[("SHAP · LinearExplainer", "blue", "sparkles"), ("确定性抽样 2,000 条", "", "database")],
    )
    bundle = get_bundle_or_none()
    if bundle is None:
        return
    explainer = bundle.explainer
    sv, X_woe, sample_index = get_global_shap(sample_size=2000)

    c1, c2 = st.columns([0.82, 1.18], gap="medium")
    with c1, st.container(key="cr-card-shap-bar"):
        ui.card_head("变量重要性", "平均 |SHAP| · 谁最影响模型")
        fig = explainer.plot_global_bar_from_values(sv)
        st.pyplot(fig)
        plt.close(fig)
    with c2, st.container(key="cr-card-shap-bee"):
        ui.card_head("SHAP 值分布", "红=特征高值 · 蓝=特征低值")
        fig2 = explainer.plot_beeswarm_from_values(sv, X_woe)
        st.pyplot(fig2)
        plt.close(fig2)

    ui.callout(
        "info",
        "读图指南",
        "左图回答“谁最重要”：平均 |SHAP| 越大，特征对模型结论的影响越强；"
        "右图回答“往哪个方向、对谁影响大”：横轴正值推高违约风险，负值降低风险，"
        "颜色表示该特征取值高低。两者都在 ln(odds) 尺度上，换算成分数需再乘 −factor。",
        icon_name="info",
    )
    st.caption(
        f"基于 {len(sample_index):,} 条确定性随机样本（seed=42）计算，并按模型参数缓存；"
        "全局图只展示方向与分布，单客户的逐因素贡献见「单客户审批」。"
    )


render()
