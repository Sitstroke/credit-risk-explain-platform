# -*- coding: utf-8 -*-
"""页面：数据概览。"""
from __future__ import annotations

import streamlit as st

from creditrisk.data.schema import FEATURE_COLUMNS, TARGET
from creditrisk.ui.state import get_dataset

SOURCE_LABELS = {"uci_xls": "UCI 原始数据（xls）", "synthetic": "模拟生成数据"}


def render() -> None:
    st.header("📊 数据概览")
    try:
        dataset = get_dataset()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"数据加载失败：{exc}")
        return
    df = dataset.df
    y = df[TARGET]

    if dataset.warning:
        st.warning(dataset.warning)
    meta = dataset.meta
    if meta is not None:
        source_name = SOURCE_LABELS.get(meta.source, meta.source)
        if meta.is_synthetic:
            st.warning(
                f"当前数据为【{source_name}】（seed={meta.seed}，{meta.rows:,} 行），"
                "仅用于演示，不代表真实客户或真实业务表现。"
            )
        else:
            st.caption(
                f"数据来源：{source_name}（{meta.source_file or '-'}，{meta.rows:,} 行；"
                f"CSV 指纹 {meta.sha256_csv[:12]}…）"
            )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("样本数", f"{len(df):,}")
    c2.metric("特征数", len(FEATURE_COLUMNS))
    c3.metric("违约样本", f"{int(y.sum()):,}")
    c4.metric("违约率", f"{y.mean():.2%}")

    st.subheader("数据说明")
    st.markdown(
        """
本平台使用 **UCI「default of credit card clients」数据集**（台湾信用卡客户违约数据）：
30000 位信用卡持卡人、23 个特征（信用额度、性别、教育、婚姻、年龄、6 期还款状态、
6 期账单金额、6 期还款金额），目标变量为「下月是否违约」。

**特征含义**：
- `LIMIT_BAL` 信用额度（新台币）；`SEX` 1=男 2=女；`EDUCATION` 1=研究生 2=大学 3=高中 4=其他
- `MARRIAGE` 1=已婚 2=单身 3=其他；`PAY_*` 还款状态（0=正常 1=延迟1月 2=严重延迟）
- `BILL_AMT*` 各期账单金额；`PAY_AMT*` 各期实际还款金额
        """
    )

    st.subheader("数据预览（前 100 行）")
    st.dataframe(df.head(100), width="stretch")

    st.subheader("违约率分布")
    import plotly.graph_objects as go

    fig = go.Figure()
    label_maps = {
        "SEX": {1: "男", 2: "女"},
        "EDUCATION": {1: "研究生", 2: "大学", 3: "高中", 4: "其他"},
        "MARRIAGE": {1: "已婚", 2: "单身", 3: "其他"},
    }
    for feat, name in [("SEX", "性别"), ("EDUCATION", "教育程度"), ("MARRIAGE", "婚姻状况")]:
        rate = df.groupby(feat)[TARGET].mean().reset_index()
        rate["label"] = rate[feat].map(label_maps[feat]).fillna(rate[feat].astype(str))
        fig.add_trace(go.Bar(x=rate["label"], y=rate[TARGET], name=name, opacity=0.8))
    fig.update_layout(
        title="不同人群的违约率对比",
        yaxis_title="违约率",
        barmode="group",
        height=380,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    st.plotly_chart(fig, width="stretch")


render()
