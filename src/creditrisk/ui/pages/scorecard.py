# -*- coding: utf-8 -*-
"""页面：评分卡构建。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from creditrisk.data.schema import FEATURE_COLUMNS, TARGET
from creditrisk.decision import DecisionPolicy
from creditrisk.training import report_to_table
from creditrisk.ui import components as ui
from creditrisk.ui.state import get_bundle_or_none, get_dataset
from creditrisk.viz.charts import iv_bar_plotly, score_distribution_plotly
from creditrisk.viz.style import PLOTLY_CONFIG

SPLIT_OPTIONS = ("留出测试集", "验证集", "训练集")
SPLIT_KEYS = {"留出测试集": "test", "验证集": "validation", "训练集": "train"}


def render() -> None:
    ui.page_header(
        "SCORECARD",
        "评分卡构建",
        "分箱、WOE/IV 与逻辑回归只在训练集拟合；验证集与留出测试集只用于评估。",
        meta=[("样本外评估", "blue", "layers"), ("逻辑回归 · 标准评分刻度", "", "shield-check")],
    )
    bundle = get_bundle_or_none()
    if bundle is None:
        return
    model = bundle.model
    report = bundle.report

    ui.section_header("样本外评估", aside="切换查看不同数据集上的指标")
    choice = st.segmented_control(
        "评估数据集",
        list(SPLIT_OPTIONS),
        default="留出测试集",
        key="scorecard_split",
        label_visibility="collapsed",
        width="content",
    )
    split_key = SPLIT_KEYS.get(choice or "留出测试集", "test")
    m = getattr(report, split_key)
    split_name = {"train": "训练集", "validation": "验证集", "test": "留出测试集"}[split_key]
    ui.metric_cards(
        [
            {
                "label": "AUC",
                "value": f"{m.auc:.4f}",
                "hint": f"{split_name} · 样本数 {report.split_sizes[split_key]:,}",
                "icon": "chart-candlestick",
            },
            {
                "label": "KS",
                "value": f"{m.ks:.4f}",
                "hint": "好 / 坏样本累计分布最大差",
                "icon": "sparkles",
                "tone": "positive",
            },
            {
                "label": "Brier",
                "value": f"{m.brier:.4f}",
                "hint": "概率预测均方误，越小越好",
                "icon": "shield-check",
                "tone": "warning",
            },
            {
                "label": "入选特征数",
                "value": f"{m.n_selected} / {len(FEATURE_COLUMNS)}",
                "hint": f"IV 总和（训练集）{m.iv_total:.2f}",
                "icon": "layers",
            },
        ]
    )
    st.caption(
        "数据集无时间字段，无法做真正的跨时间验证（OOT）；这里使用按目标分层的训练 / 验证 / 留出测试切分。"
    )
    with st.expander("查看三份数据集评估明细"):
        st.dataframe(report_to_table(report), width="stretch", hide_index=True)

    c1, c2 = st.columns([1.45, 1], gap="medium")
    with c1, st.container(key="cr-card-iv"):
        ui.card_head("变量信息值 IV", ">0.1 强预测力 · 0.02~0.1 中等 · <0.02 弱")
        st.plotly_chart(iv_bar_plotly(model.feature_iv_), width="stretch", config=PLOTLY_CONFIG)
    with c2, st.container(key="cr-card-scale"):
        ui.card_head("评分刻度", "基准分 ↔ odds 的可解释换算")
        scale = model.scale
        ui.kv_rows(
            [
                ("基准分", f"{scale.base_points:.0f}"),
                ("factor", f"{scale.factor:.4f}"),
                ("offset", f"{scale.offset:.4f}"),
                ("基准 odds(好:坏)", f"{scale.target_odds:g}"),
                ("PDO", f"{scale.pdo:g}"),
            ]
        )
        ui.formula("score = offset − factor × ln(坏 odds)\n      = offset + factor × ln(好 odds)")
        st.caption("odds 每翻一倍，评分增加 PDO 分；基准分对应基准 odds。")

    with st.container(key="cr-card-table"):
        ui.card_head("评分卡明细表", "分数贡献 = −factor × 回归系数 × WOE · 正分推高信用分")
        table = model.get_scorecard_table()
        st.dataframe(
            table.drop(columns=["特征代码"]),
            width="stretch",
            hide_index=True,
            column_config={"分数贡献": st.column_config.NumberColumn(format="%.1f")},
        )

    try:
        dataset = get_dataset()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"数据加载失败：{exc}")
        return
    scores = model.predict_score(dataset.df.loc[:, list(FEATURE_COLUMNS)])
    thresholds = DecisionPolicy.from_reference_scores().score_thresholds(model.scale)
    with st.container(key="cr-card-distribution"):
        ui.card_head("全量评分分布", "按是否违约分色 · 虚线为均值，落入范围的阈值线会标出")
        st.plotly_chart(
            score_distribution_plotly(
                pd.Series(scores, name="score"),
                dataset.df[TARGET],
                thresholds=(thresholds.review_score, thresholds.pass_score),
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )


render()
