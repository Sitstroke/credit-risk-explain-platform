# -*- coding: utf-8 -*-
"""页面：单客户审批解释。"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from creditrisk.data.schema import FEATURE_COLUMNS
from creditrisk.decision import DecisionPolicy
from creditrisk.ui.state import get_bundle_or_none, get_dataset


def manual_input_form() -> pd.Series:
    """手动输入特征的表单。"""
    st.markdown("#### 基本信息")
    c1, c2, c3, c4 = st.columns(4)
    sex = c1.selectbox("性别", [1, 2], format_func=lambda v: "男" if v == 1 else "女", key="manual_sex")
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
    age = c4.number_input("年龄", 21, 90, 35, key="manual_age")

    c1, c2 = st.columns(2)
    limit_bal = c1.number_input(
        "信用额度（新台币）", 10000, 1000000, 200000, step=10000, key="manual_limit"
    )
    st.markdown("#### 还款状态（0=正常 / 1=延迟1月 / 2=严重延迟）")
    pay_cols = st.columns(6)
    pays: dict[str, int] = {}
    for i, col in enumerate(pay_cols):
        key = "PAY_0" if i == 0 else f"PAY_{i + 1}"
        pays[key] = col.selectbox(f"{key}", [0, 1, 2], key=f"pay_{key}")

    st.markdown("#### 账单金额（新台币）")
    bill_cols = st.columns(3)
    bills: dict[str, int] = {}
    for i in range(6):
        bills[f"BILL_AMT{i + 1}"] = bill_cols[i % 3].number_input(
            f"BILL_AMT{i + 1}", 0, 2000000, 30000, step=5000, key=f"bill_{i}"
        )

    st.markdown("#### 还款金额（新台币）")
    amt_cols = st.columns(3)
    amts: dict[str, int] = {}
    for i in range(6):
        amts[f"PAY_AMT{i + 1}"] = amt_cols[i % 3].number_input(
            f"PAY_AMT{i + 1}", 0, 2000000, 5000, step=1000, key=f"amt_{i}"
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


def render() -> None:
    st.header("🧑 单客户审批解释")
    bundle = get_bundle_or_none()
    if bundle is None:
        return
    try:
        dataset = get_dataset()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"数据加载失败：{exc}")
        return

    mode = st.radio("选择输入方式", ["🎲 随机抽取客户", "✍️ 手动输入特征"], horizontal=True)
    if mode.startswith("🎲"):
        if "random_index" not in st.session_state or st.button("🎲 重新抽取"):
            st.session_state["random_index"] = int(
                dataset.df.sample(1, random_state=None).index[0]
            )
        row = dataset.df.loc[st.session_state["random_index"], list(FEATURE_COLUMNS)]
        st.caption("客户信息：ID=" + str(st.session_state["random_index"]))
    else:
        row = manual_input_form()

    try:
        expl = bundle.explainer.explain(row.to_frame().T)
    except ValueError as exc:
        st.error(f"客户信息无法评分：{exc}")
        return

    proba = float(expl.proba[0])
    score = float(expl.score[0])
    policy = DecisionPolicy.from_reference_scores()
    decision = policy.decide(proba)
    thresholds = policy.score_thresholds(bundle.model.scale)

    st.subheader("审批结果")
    if expl.unknown_categories:
        st.warning(f"存在训练集未出现过的类别取值，这些特征按中性 WOE=0 处理：{expl.unknown_categories}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("预测违约概率", f"{proba:.2%}")
    c2.metric("信用评分", f"{score:.0f} 分")
    c3.metric("基准分", f"{expl.base_score:.0f} 分")
    with c4:
        st.markdown("**审批结论**")
        if decision.level == "pass":
            st.success(decision.label)
        elif decision.level == "review":
            st.warning(decision.label)
        else:
            st.error(decision.label)

    st.subheader("解释：为什么给出这个结论？")
    fig = bundle.explainer.plot_waterfall(expl.explanations[0])
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("分数分解明细")
    st.dataframe(
        bundle.explainer.reason_table(expl.explanations[0], row),
        width="stretch",
        hide_index=True,
    )

    st.subheader("业务人员说明")
    for line in bundle.explainer.reason_text(expl.explanations[0], row, proba, score):
        st.markdown(line)

    st.caption(
        f"注：审批阈值为当前评分刻度下的演示配置（分数 ≥ {thresholds.pass_score:.1f} 通过，"
        f"{thresholds.review_score:.1f}~{thresholds.pass_score:.1f} 人工复核，"
        f"< {thresholds.review_score:.1f} 拒绝；对应 PD 阈值 {policy.pass_pd:.2%} / {policy.review_pd:.2%}）。"
        "实际部署需按银行风险偏好与监管要求标定。"
    )


render()
