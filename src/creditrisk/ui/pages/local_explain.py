# -*- coding: utf-8 -*-
"""页面：单客户审批解释。"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from creditrisk.data.schema import FEATURE_CN, FEATURE_COLUMNS
from creditrisk.decision import DecisionPolicy
from creditrisk.ui import components as ui
from creditrisk.ui.state import get_bundle_or_none, get_dataset

PAY_LABELS = {0: "正常", 1: "延迟 1 月", 2: "严重延迟"}


def manual_input_form() -> pd.Series:
    """手动输入特征：按信息类型分为三张卡片。"""
    with st.container(key="cr-card-form-basic"):
        ui.card_head("基本信息", "额度、年龄与人群属性")
        c1, c2, c3 = st.columns(3, gap="small")
        sex = c1.selectbox(
            "性别", [1, 2], format_func=lambda v: "男" if v == 1 else "女", key="manual_sex"
        )
        edu = c2.selectbox(
            "教育程度",
            [1, 2, 3, 4],
            format_func=lambda v: {1: "研究生", 2: "大学", 3: "高中", 4: "其他"}[v],
            key="manual_edu",
        )
        mar = c3.selectbox(
            "婚姻状况",
            [1, 2, 3],
            format_func=lambda v: {1: "已婚", 2: "单身", 3: "其他"}[v],
            key="manual_mar",
        )
        c4, c5 = st.columns(2, gap="small")
        age = c4.number_input("年龄", 21, 90, 35, key="manual_age")
        limit_bal = c5.number_input(
            "信用额度（新台币）", 10000, 1000000, 200000, step=10000, key="manual_limit"
        )

    with st.container(key="cr-card-form-pay"):
        ui.card_head("6 期还款状态", "正常 / 延迟 1 月 / 严重延迟")
        pay_cols = st.columns(6, gap="small")
        pays: dict[str, int] = {}
        for i, col in enumerate(pay_cols):
            key = "PAY_0" if i == 0 else f"PAY_{i + 1}"
            pays[key] = col.selectbox(
                FEATURE_CN[key],
                [0, 1, 2],
                format_func=lambda v: PAY_LABELS[v],
                key=f"pay_{key}",
            )

    with st.container(key="cr-card-form-amounts"):
        ui.card_head("账单与还款金额", "新台币 · 6 期账单金额与对应还款金额")
        bill_col, amt_col = st.columns(2, gap="large")
        bills: dict[str, int] = {}
        amts: dict[str, int] = {}
        with bill_col:
            cols = st.columns(3, gap="small")
            for i in range(6):
                name = f"BILL_AMT{i + 1}"
                bills[name] = cols[i % 3].number_input(
                    FEATURE_CN[name],
                    0,
                    2000000,
                    30000,
                    step=5000,
                    key=f"bill_{i}",
                )
        with amt_col:
            cols = st.columns(3, gap="small")
            for i in range(6):
                name = f"PAY_AMT{i + 1}"
                amts[name] = cols[i % 3].number_input(
                    FEATURE_CN[name],
                    0,
                    2000000,
                    5000,
                    step=1000,
                    key=f"amt_{i}",
                )

    data = {
        "LIMIT_BAL": limit_bal,
        "SEX": sex,
        "EDUCATION": edu,
        "MARRIAGE": mar,
        "AGE": age,
        **pays,
        **bills,
        **amts,
    }
    return pd.Series(data, name="手动输入客户")


def _decision_sub(policy: DecisionPolicy, level: str, proba: float) -> str:
    if level == "pass":
        return (
            f"违约概率 {proba:.2%} 低于通过阈值（PD ≤ {policy.pass_pd:.2%}），"
            "按演示策略自动通过。"
        )
    if level == "review":
        return (
            f"违约概率 {proba:.2%} 落在复核区间（PD {policy.pass_pd:.2%}–{policy.review_pd:.2%}），"
            "建议人工复核，并核对下方主要原因。"
        )
    return (
        f"违约概率 {proba:.2%} 高于复核阈值（PD > {policy.review_pd:.2%}），"
        "按演示策略拒绝；下方列出拉低评分的主要因素。"
    )


def render() -> None:
    ui.page_header(
        "DECISION EXPLANATION",
        "单客户审批解释",
        "输入或随机抽取一位客户，看清违约概率、信用评分从基准分到最终结论的每一分贡献。",
        meta=[("单客户视角", "blue", "user-round-search"), ("SHAP 分数分解", "", "layers")],
    )
    bundle = get_bundle_or_none()
    if bundle is None:
        return
    try:
        dataset = get_dataset()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"数据加载失败：{exc}")
        return

    with st.container(key="cr-card-controls"):
        ui.card_head("选择客户", "随机抽取或手动输入；修改后自动重新计算")
        c1, c2 = st.columns([3, 1], vertical_alignment="center", gap="small")
        with c1:
            mode = st.segmented_control(
                "输入方式",
                ("随机抽取客户", "手动输入特征"),
                default="随机抽取客户",
                key="input_mode",
                label_visibility="collapsed",
                width="content",
            )
        refresh = False
        if (mode or "").startswith("随机"):
            refresh = c2.button(
                "重新抽取", icon=":material/refresh:", key="resample", width="stretch"
            )

    if (mode or "").startswith("随机"):
        if "random_index" not in st.session_state or refresh:
            st.session_state["random_index"] = int(
                dataset.df.sample(1, random_state=None).index[0]
            )
        idx = st.session_state["random_index"]
        row = dataset.df.loc[idx, list(FEATURE_COLUMNS)]
        st.markdown(
            '<div class="cr-meta">'
            f'<span class="cr-chip cr-chip--blue">客户 ID #{idx}</span>'
            f'<span class="cr-chip">随机抽取 · 共 {len(dataset.df):,} 条记录</span>'
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        row = manual_input_form()

    try:
        expl = bundle.explainer.explain(row.to_frame().T)
    except ValueError as exc:
        ui.callout("danger", "客户信息无法评分", str(exc))
        return

    proba = float(expl.proba[0])
    score = float(expl.score[0])
    policy = DecisionPolicy.from_reference_scores()
    decision = policy.decide(proba)
    thresholds = policy.score_thresholds(bundle.model.scale)

    if expl.unknown_categories:
        ui.callout(
            "warning",
            "存在训练集未出现过的类别取值",
            f"这些特征按中性 WOE=0 处理：{expl.unknown_categories}",
        )

    distance = thresholds.pass_score - score
    if proba <= policy.pass_pd:
        proba_tone = "positive"
    elif proba <= policy.review_pd:
        proba_tone = "warning"
    else:
        proba_tone = "danger"
    if distance > 0.5:
        distance_text, distance_tone = f"还差 {distance:.0f} 分", "neutral"
    elif distance < -0.5:
        distance_text, distance_tone = f"高出 {-distance:.0f} 分", "positive"
    else:
        distance_text, distance_tone = "刚好达标", "positive"
    ui.decision_panel(
        score=score,
        pass_score=thresholds.pass_score,
        review_score=thresholds.review_score,
        level=decision.level,
        label=decision.label,
        sub=_decision_sub(policy, decision.level, proba),
        metrics=[
            {
                "label": "违约概率",
                "value": f"{proba:.2%}",
                "hint": f"通过 PD ≤ {policy.pass_pd:.2%}",
                "tone": proba_tone,
            },
            {
                "label": "基准分",
                "value": f"{expl.base_score:.0f}",
                "hint": "训练集背景上的期望评分",
            },
            {
                "label": "距通过线",
                "value": distance_text,
                "hint": f"通过线 {thresholds.pass_score:.0f} 分",
                "tone": distance_tone,
            },
        ],
    )

    ui.section_header("为什么给出这个结论？", aside="瀑布图看逐项累加，原因卡看最重要的几项")
    c1, c2 = st.columns([1.12, 1], gap="medium")
    with c1, st.container(key="cr-card-waterfall"):
        ui.card_head("SHAP 瀑布图", "横轴为 ln(odds)：正值 = 违约风险上升（红色）· 分数影响 = −factor × SHAP")
        fig = bundle.explainer.plot_waterfall(expl.explanations[0])
        st.pyplot(fig)
        plt.close(fig)
    with c2, st.container(key="cr-card-reasons"):
        ui.card_head("业务人员说明", "按 |分数影响| 排序 · 最多 4 条")
        items = bundle.explainer.reason_items(expl.explanations[0], row, top_k=4)
        ui.reason_cards(items)

    ui.section_header("分数分解明细", aside="正分 = 有利因素（绿）· 负分 = 风险因素（红）")
    breakdown = bundle.explainer.reason_table(expl.explanations[0], row)
    with st.container(key="cr-card-breakdown"):
        ui.impact_table(breakdown)
        with st.expander("查看完整数值明细"):
            st.dataframe(breakdown, width="stretch", hide_index=True)

    st.caption(
        f"注：审批阈值为当前评分刻度下的演示配置（分数 ≥ {thresholds.pass_score:.1f} 通过，"
        f"{thresholds.review_score:.1f}~{thresholds.pass_score:.1f} 人工复核，"
        f"< {thresholds.review_score:.1f} 拒绝；对应 PD 阈值 {policy.pass_pd:.2%} / {policy.review_pd:.2%}）。"
        "实际部署需按银行风险偏好与监管要求标定。"
    )


render()
