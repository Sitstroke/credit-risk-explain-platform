# -*- coding: utf-8 -*-
"""页面：评分卡构建。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from creditrisk.data.schema import FEATURE_COLUMNS, TARGET
from creditrisk.training import report_to_table
from creditrisk.ui.state import get_bundle_or_none, get_dataset
from creditrisk.viz.charts import iv_bar_plotly, score_distribution_plotly


def render() -> None:
    st.header("🏦 评分卡构建")
    bundle = get_bundle_or_none()
    if bundle is None:
        return
    model = bundle.model
    report = bundle.report

    st.subheader("模型指标（样本外评估）")
    m = report.test
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("留出测试集 AUC", f"{m.auc:.4f}")
    c2.metric("留出测试集 KS", f"{m.ks:.4f}")
    c3.metric("入选特征数", f"{m.n_selected} / {len(FEATURE_COLUMNS)}")
    c4.metric("IV 总和（训练集）", f"{m.iv_total:.2f}")
    st.caption(
        "分箱、WOE、IV 筛选与逻辑回归仅在训练集拟合；验证集/留出测试集不参与拟合。"
        "数据集无时间字段，无法做真正的跨时间验证（OOT），报告使用按目标分层的留出切分。"
    )
    st.dataframe(report_to_table(report), width="stretch", hide_index=True)

    st.subheader("评分刻度")
    scale = model.scale
    c1, c2, c3 = st.columns(3)
    c1.metric("基准分", f"{scale.base_points:.0f}")
    c2.metric("factor", f"{scale.factor:.4f}")
    c3.metric("offset", f"{scale.offset:.4f}")
    st.caption(
        f"基准 odds(好:坏)={scale.target_odds:g}，PDO={scale.pdo:g}；"
        "score = offset − factor × ln(坏 odds)。"
    )

    st.subheader("变量信息值 IV")
    st.plotly_chart(iv_bar_plotly(model.feature_iv_), width="stretch")

    st.subheader("评分卡明细表")
    st.caption("分数贡献 = -factor × 回归系数 × WOE（正分推高信用分，负分拉低信用分）")
    table = model.get_scorecard_table()
    st.dataframe(
        table.drop(columns=["特征代码"]),
        width="stretch",
        hide_index=True,
        column_config={"分数贡献": st.column_config.NumberColumn(format="%.1f")},
    )

    st.subheader("全量评分分布")
    try:
        dataset = get_dataset()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"数据加载失败：{exc}")
        return
    scores = model.predict_score(dataset.df.loc[:, list(FEATURE_COLUMNS)])
    st.plotly_chart(
        score_distribution_plotly(pd.Series(scores, name="score"), dataset.df[TARGET]),
        width="stretch",
    )


render()
