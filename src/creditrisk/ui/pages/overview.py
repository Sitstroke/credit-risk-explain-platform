# -*- coding: utf-8 -*-
"""页面：数据概览。"""
from __future__ import annotations

import streamlit as st

from creditrisk.data.schema import FEATURE_COLUMNS, TARGET
from creditrisk.ui import components as ui
from creditrisk.ui.state import get_dataset
from creditrisk.viz.style import CYAN, INDIGO, PLOTLY_CONFIG, PRIMARY, apply_plotly_theme

SOURCE_LABELS = {"uci_xls": "UCI 原始数据（xls）", "synthetic": "模拟生成数据"}


def _default_rate_chart(df):
    import plotly.graph_objects as go

    fig = go.Figure()
    label_maps = {
        "SEX": {1: "男", 2: "女"},
        "EDUCATION": {1: "研究生", 2: "大学", 3: "高中", 4: "其他"},
        "MARRIAGE": {1: "已婚", 2: "单身", 3: "其他"},
    }
    colors = [PRIMARY, CYAN, INDIGO]
    for (feat, name), color in zip(
        [("SEX", "性别"), ("EDUCATION", "教育程度"), ("MARRIAGE", "婚姻状况")], colors, strict=True
    ):
        rate = df.groupby(feat)[TARGET].mean().reset_index()
        rate["label"] = rate[feat].map(label_maps[feat]).fillna(rate[feat].astype(str))
        fig.add_trace(
            go.Bar(
                x=rate["label"],
                y=rate[TARGET],
                name=name,
                marker=dict(color=color, cornerradius=5),
                hovertemplate="%{x}<br>违约率 %{y:.2%}<extra>" + name + "</extra>",
            )
        )
    apply_plotly_theme(fig, height=360, showlegend=True, margin=dict(l=8, r=12, t=34, b=8))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_yaxes(tickformat=".0%", title_text="违约率", range=[0, None])
    fig.update_xaxes(title_text="")
    return fig


def render() -> None:
    try:
        dataset = get_dataset()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"数据加载失败：{exc}")
        return
    df = dataset.df
    y = df[TARGET]
    meta = dataset.meta

    meta_chips: list[tuple] = []
    if meta is not None:
        meta_chips.append(
            (
                SOURCE_LABELS.get(meta.source, meta.source),
                "green" if meta.source == "uci_xls" else "amber",
                "database",
            )
        )
    else:
        meta_chips.append(("来源未登记", "amber", "database"))
    meta_chips.append((f"{len(df):,} 条记录", "blue", "layers"))
    meta_chips.append((f"违约率 {y.mean():.2%}", "", "shield-check"))

    ui.page_header(
        "DATA OVERVIEW",
        "数据概览",
        "先看清数据，再谈模型：样本规模、违约率与关键字段一屏掌握。",
        meta=meta_chips,
    )

    if dataset.warning:
        ui.callout("warning", "数据来源提示", dataset.warning)
    if meta is not None and meta.is_synthetic:
        ui.callout(
            "warning",
            "当前使用模拟数据",
            f"seed={meta.seed}，{meta.rows:,} 行，仅用于演示，不代表真实客户或真实业务表现。",
        )

    ui.metric_cards(
        [
            {
                "label": "样本数",
                "value": f"{len(df):,}",
                "hint": "信用卡持卡人记录",
                "icon": "database",
            },
            {
                "label": "特征数",
                "value": f"{len(FEATURE_COLUMNS)}",
                "hint": "额度 / 年龄 / 6 期账单与还款",
                "icon": "layers",
            },
            {
                "label": "违约样本",
                "value": f"{int(y.sum()):,}",
                "hint": "目标变量 = 1 的客户",
                "icon": "shield-check",
                "tone": "warning",
            },
            {
                "label": "违约率",
                "value": f"{y.mean():.2%}",
                "hint": "下月是否违约的总体占比",
                "icon": "chart-candlestick",
                "tone": "danger",
            },
        ]
    )

    c1, c2 = st.columns([0.95, 1.05], gap="medium")
    with c1, st.container(key="cr-card-notes"):
        ui.card_head("数据说明", "UCI 信用卡违约数据集")
        st.markdown(
            "本平台使用 **UCI「default of credit card clients」** 台湾信用卡客户违约数据："
            "包含信用额度、性别、教育、婚姻、年龄、6 期还款状态、6 期账单金额与还款金额，"
            "目标变量为「下月是否违约」。\n\n"
            "- `LIMIT_BAL` 信用额度（新台币）；`SEX` 1=男 2=女；"
            "`EDUCATION` 1=研究生 2=大学 3=高中 4=其他\n"
            "- `MARRIAGE` 1=已婚 2=单身 3=其他；`PAY_*` 还款状态（0=正常 1=延迟 1 月 2=严重延迟）\n"
            "- `BILL_AMT*` 各期账单金额；`PAY_AMT*` 各期实际还款金额"
        )
    with c2, st.container(key="cr-card-default-rate"):
        ui.card_head("违约率分布", "按性别 / 教育程度 / 婚姻状况分组")
        st.plotly_chart(_default_rate_chart(df), width="stretch", config=PLOTLY_CONFIG)

    with st.container(key="cr-card-preview"):
        ui.card_head("数据预览", "前 100 行 · 完整字段在「评分卡构建」中参与建模")
        st.dataframe(df.head(100), width="stretch", hide_index=True)
    st.caption(
        "提示：`PAY_*` 在建模前会归并为 正常（≤0）/ 延迟 1 月 / 严重延迟（≥2） 三档；"
        "其余字段含义保持与原始数据一致。"
    )


render()
