# -*- coding: utf-8 -*-
"""页面：全局解释（SHAP）。"""
from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from creditrisk.ui.state import get_bundle_or_none, get_global_shap


def render() -> None:
    st.header("🔍 全局解释（SHAP）")
    bundle = get_bundle_or_none()
    if bundle is None:
        return

    st.markdown(
        """
**SHAP（SHapley Additive exPlanations）** 用博弈论的 Shapley 值把逻辑回归的预测
`ln(odds)` 分解到每个特征上。本平台额外将其换算为 **信用分数影响**
（分数影响 = -factor × SHAP 值），便于业务人员直接理解。
        """
    )

    sv, X_woe, sample_index = get_global_shap(sample_size=2000)
    st.caption(f"以下图表基于 {len(sample_index):,} 条确定性随机样本（seed=42）计算，并按参数缓存。")

    st.subheader("变量重要性（平均 |SHAP|）")
    fig = bundle.explainer.plot_global_bar_from_values(sv)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("SHAP 值分布（beeswarm）")
    st.caption("红色 = 特征高值，蓝色 = 特征低值；横轴正值推高违约风险，负值降低风险")
    fig2 = bundle.explainer.plot_beeswarm_from_values(sv, X_woe)
    st.pyplot(fig2)
    plt.close(fig2)


render()
