# -*- coding: utf-8 -*-
"""
🏦 风控决策解释平台 —— Streamlit 主应用

启动方式（在项目根目录执行）：
    streamlit run app.py

功能：
    1. 数据概览          —— 数据集基本情况
    2. 评分卡构建        —— 分箱/WOE/IV/逻辑回归/评分刻度 + 模型指标
    3. 全局解释          —— SHAP 变量重要性、beeswarm 分布
    4. 单客户审批解释    —— 违约概率 + 评分 + waterfall + 分数分解 + 自然语言说明
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from astock import LAST_SOURCE, backtest_ma, compute_indicators, fetch_stock_data, stock_score  # noqa: E402
from data_loader import TARGET, cn_name, get_feature_columns, load_data  # noqa: E402
from explain import RiskExplainer  # noqa: E402
from scorecard import ScorecardModel  # noqa: E402
from visualize import iv_bar_plotly, score_distribution_plotly, set_chinese_font  # noqa: E402

set_chinese_font()
st.set_page_config(page_title="风控决策解释平台", page_icon="🏦", layout="wide")

PAGES = ["📊 数据概览", "🏦 评分卡构建", "🔍 全局解释", "🧑 单客户审批解释", "📈 A 股量化分析"]


# ------------------------------------------------------------------ 模型构建（缓存）
@st.cache_resource(show_spinner="正在构建评分卡模型，请稍候…")
def build_model(n_bins: int, base_points: float, target_odds: float, pdo: float, min_iv: float):
    df = load_data()
    X = df[get_feature_columns()]
    y = df[TARGET]
    sc = ScorecardModel(
        n_bins=n_bins, base_points=base_points, target_odds=target_odds, pdo=pdo, min_iv=min_iv
    ).fit(X, y)
    expl = RiskExplainer(sc, X)
    return sc, expl, df


def get_model():
    """读取侧边栏参数并构建/复用模型。"""
    n_bins = st.session_state["n_bins"]
    base_points = st.session_state["base_points"]
    target_odds = st.session_state["target_odds"]
    pdo = st.session_state["pdo"]
    min_iv = st.session_state["min_iv"]
    return build_model(n_bins, base_points, target_odds, pdo, min_iv)


def approve_decision(score: float) -> tuple[str, str]:
    """演示用审批规则：分数越高风险越低。"""
    if score >= 650:
        return "✅ 通过（自动批准）", "green"
    if score >= 550:
        return "⚠️ 人工复核", "orange"
    return "❌ 拒绝", "red"


# ------------------------------------------------------------------ 页面 1
def page_overview() -> None:
    st.header("📊 数据概览")
    df = load_data()
    X = df[get_feature_columns()]
    y = df[TARGET]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("样本数", f"{len(df):,}")
    c2.metric("特征数", len(X.columns))
    c3.metric("违约样本", f"{y.sum():,}")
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
    for feat, name in [("SEX", "性别"), ("EDUCATION", "教育程度"), ("MARRIAGE", "婚姻状况")]:
        rate = df.groupby(feat)[TARGET].mean().reset_index()
        label_map = {
            "SEX": {1: "男", 2: "女"},
            "EDUCATION": {1: "研究生", 2: "大学", 3: "高中", 4: "其他"},
            "MARRIAGE": {1: "已婚", 2: "单身", 3: "其他"},
        }
        rate["label"] = rate[feat].map(label_map[feat])
        fig.add_trace(
            go.Bar(x=rate["label"], y=rate[TARGET], name=name, opacity=0.8)
        )
    fig.update_layout(
        title="不同人群的违约率对比",
        yaxis_title="违约率",
        barmode="group",
        height=380,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------ 页面 2
def page_scorecard() -> None:
    st.header("🏦 评分卡构建")
    sc, expl, df = get_model()

    st.subheader("模型指标")
    m = sc.train_metrics_
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC", f"{m['auc']:.4f}")
    c2.metric("KS", f"{m['ks']:.4f}")
    c3.metric("入选特征数", f"{m['n_selected']} / 23")
    c4.metric("IV 总和", f"{m['iv_total']:.2f}")

    st.subheader("评分刻度")
    c1, c2, c3 = st.columns(3)
    c1.metric("基准分", f"{sc.base_points:.0f}")
    c2.metric("factor", f"{sc.factor:.4f}")
    c3.metric("offset", f"{sc.offset:.4f}")

    st.subheader("变量信息值 IV")
    st.plotly_chart(iv_bar_plotly(sc.feature_iv_), width="stretch")

    st.subheader("评分卡明细表")
    st.caption("分数贡献 = -factor × 回归系数 × WOE（正分推高信用分，负分拉低信用分）")
    table = sc.get_scorecard_table()
    st.dataframe(
        table.drop(columns=["特征代码"]),
        width="stretch",
        column_config={"分数贡献": st.column_config.NumberColumn(format="%.1f")},
    )

    st.subheader("全量评分分布")
    scores = sc.predict_score(df[get_feature_columns()])
    st.plotly_chart(
        score_distribution_plotly(pd.Series(scores, name="score"), df[TARGET]),
        width="stretch",
    )


# ------------------------------------------------------------------ 页面 3
def page_global() -> None:
    st.header("🔍 全局解释（SHAP）")
    sc, expl, df = get_model()
    X = df[get_feature_columns()]

    st.markdown(
        """
**SHAP（SHapley Additive exPlanations）** 用博弈论的 Shapley 值把逻辑回归的预测
`ln(odds)` 分解到每个特征上。本平台额外将其换算为 **信用分数影响**
（分数影响 = -factor × SHAP 值），便于业务人员直接理解。
        """
    )

    st.subheader("变量重要性（平均 |SHAP|）")
    st.pyplot(expl.global_bar_plot(X))

    st.subheader("SHAP 值分布（beeswarm）")
    st.caption("红色 = 特征高值，蓝色 = 特征低值；横轴正值推高违约风险，负值降低风险")
    st.pyplot(expl.global_beeswarm(X))


# ------------------------------------------------------------------ 页面 4
def page_local() -> None:
    st.header("🧑 单客户审批解释")
    sc, expl, df = get_model()

    mode = st.radio("选择输入方式", ["🎲 随机抽取客户", "✍️ 手动输入特征"], horizontal=True)

    if mode.startswith("🎲"):
        if "random_row" not in st.session_state or st.button("🎲 重新抽取"):
            st.session_state["random_row"] = df.sample(1, random_state=None).iloc[0]
        row = st.session_state["random_row"]
        st.caption("客户信息：ID=" + str(row.name))
    else:
        row = manual_input_form()

    proba = float(sc.predict_proba(row.to_frame().T)[0])
    score = float(sc.predict_score(row.to_frame().T)[0])
    decision, color = approve_decision(score)

    st.subheader("审批结果")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("预测违约概率", f"{proba:.2%}")
    c2.metric("信用评分", f"{score:.0f} 分")
    c3.metric("基准分", f"{expl.base_score:.0f} 分")
    c4.markdown(f"### <span style='color:{color}'>{decision}</span>", unsafe_allow_html=True)

    st.subheader("解释：为什么给出这个结论？")
    st.pyplot(expl.local_waterfall(row))

    st.subheader("分数分解明细")
    st.dataframe(expl.local_score_breakdown(row), width="stretch")

    st.subheader("业务人员说明")
    for line in expl.local_text(row, proba, score):
        st.markdown(line)
    st.caption(
        "注：审批阈值为演示配置（≥650 通过，550~650 人工复核，<550 拒绝）。"
        "实际部署需按银行风险偏好与监管要求标定。"
    )


def manual_input_form() -> pd.Series:
    """手动输入特征的表单。"""
    st.markdown("#### 基本信息")
    c1, c2, c3, c4 = st.columns(4)
    sex = c1.selectbox("性别", [1, 2], format_func=lambda v: "男" if v == 1 else "女")
    edu = c2.selectbox("教育程度", [1, 2, 3, 4],
                       format_func=lambda v: {1: "研究生", 2: "大学", 3: "高中", 4: "其他"}[v])
    mar = c3.selectbox("婚姻状况", [1, 2, 3],
                       format_func=lambda v: {1: "已婚", 2: "单身", 3: "其他"}[v])
    age = c4.number_input("年龄", 21, 90, 35)

    c1, c2 = st.columns(2)
    limit_bal = c1.number_input("信用额度（新台币）", 10000, 1000000, 200000, step=10000)
    st.markdown("#### 还款状态（0=正常 / 1=延迟1月 / 2=严重延迟）")
    pay_cols = st.columns(6)
    pays = {}
    for i, col in enumerate(pay_cols):
        key = "PAY_0" if i == 0 else f"PAY_{i + 1}"
        pays[key] = col.selectbox(f"{key}", [0, 1, 2], key=f"pay_{key}")

    st.markdown("#### 账单金额（新台币）")
    bill_cols = st.columns(3)
    bills = {}
    for i in range(6):
        bills[f"BILL_AMT{i + 1}"] = bill_cols[i % 3].number_input(
            f"BILL_AMT{i + 1}", 0, 2000000, 30000, step=5000, key=f"bill_{i}"
        )

    st.markdown("#### 还款金额（新台币）")
    amt_cols = st.columns(3)
    amts = {}
    for i in range(6):
        amts[f"PAY_AMT{i + 1}"] = amt_cols[i % 3].number_input(
            f"PAY_AMT{i + 1}", 0, 2000000, 5000, step=1000, key=f"amt_{i}"
        )

    data = {
        "LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": edu,
        "MARRIAGE": mar, "AGE": age,
        **pays, **bills, **amts,
    }
    return pd.Series(data, name="手动输入客户")


# ------------------------------------------------------------------ 页面 5（A 股）
def kline_chart(ind: pd.DataFrame):
    """K 线 + 均线图。"""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=ind["date"], open=ind["open"], high=ind["high"],
            low=ind["low"], close=ind["close"], name="K线",
        )
    )
    for ma, color in [("ma5", "#F39C12"), ("ma20", "#2980B9"), ("ma60", "#8E44AD")]:
        if ma in ind.columns:
            fig.add_trace(go.Scatter(x=ind["date"], y=ind[ma], name=ma.upper(), line=dict(width=1.2, color=color)))
    fig.update_layout(
        xaxis_rangeslider_visible=False, height=480,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


def factor_bar(score: dict):
    """个股因子得分条形图。"""
    import plotly.graph_objects as go

    names = list(score["factors"].keys())
    vals = list(score["factors"].values())
    fig = go.Figure(
        go.Bar(x=vals, y=names, orientation="h", marker_color="#27AE60", text=vals, textposition="outside")
    )
    fig.update_layout(xaxis=dict(range=[0, 100]), height=300, margin=dict(l=10, r=10, t=20, b=10))
    return fig


def indicator_chart(ind: pd.DataFrame):
    """RSI + MACD 子图。"""
    from plotly.subplots import make_subplots

    import plotly.graph_objects as go

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.4, 0.6],
        vertical_spacing=0.06, subplot_titles=("RSI(14)", "MACD(12,26,9)"),
    )
    fig.add_trace(go.Scatter(x=ind["date"], y=ind["rsi14"], name="RSI14", line=dict(color="#8E44AD")), row=1, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="red", row=1, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="green", row=1, col=1)
    fig.add_trace(go.Scatter(x=ind["date"], y=ind["macd_dif"], name="DIF", line=dict(color="#2980B9")), row=2, col=1)
    fig.add_trace(go.Scatter(x=ind["date"], y=ind["macd_dea"], name="DEA", line=dict(color="#E67E22")), row=2, col=1)
    colors = ["#E74C3C" if v >= 0 else "#2ECC71" for v in ind["macd_hist"]]
    fig.add_trace(
        go.Bar(x=ind["date"], y=ind["macd_hist"], name="MACD柱", marker_color=colors, opacity=0.55),
        row=2, col=1,
    )
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def nav_chart(nav_df: pd.DataFrame):
    """回测净值曲线对比。"""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=nav_df["date"], y=nav_df["策略"], name="双均线策略", line=dict(color="#E67E22", width=2)))
    fig.add_trace(
        go.Scatter(x=nav_df["date"], y=nav_df["买入持有"], name="买入持有", line=dict(color="#7F8C8D", width=2, dash="dash"))
    )
    fig.update_layout(height=400, yaxis_title="净值（初始 10 万）", margin=dict(l=10, r=10, t=30, b=10))
    return fig


def page_astock() -> None:
    st.header("📈 A 股量化分析")
    st.caption("数据源：akshare（新浪/东方财富，本地自动缓存）；离线时自动回退为模拟行情")

    with st.sidebar.expander("A 股参数", expanded=True):
        symbol = st.text_input("股票代码（600000 / sz000001）", "600000")
        start = st.text_input("开始日期 YYYYMMDD", "20240101")
        end = st.text_input("结束日期 YYYYMMDD", "20241231")
        fast = st.slider("回测快线 MA", 3, 15, 5)
        slow = st.slider("回测慢线 MA", 10, 60, 20)

    if slow <= fast:
        st.error("慢线 MA 必须大于快线 MA")
        return

    try:
        df = fetch_stock_data(symbol, start, end)
    except Exception as e:  # noqa: BLE001
        st.error(f"数据拉取失败：{e}")
        return

    st.info(
        f"数据来源：{LAST_SOURCE['source']} · 共 {len(df)} 个交易日"
        f"（{df['date'].min().date()} ~ {df['date'].max().date()}）"
    )

    ind = compute_indicators(df)

    st.subheader("K 线图（含均线）")
    st.plotly_chart(kline_chart(ind), width="stretch")

    st.subheader("个股多因子评分（0-100）")
    score = stock_score(df)
    c1, c2 = st.columns([1, 3])
    c1.metric("综合评分", f"{score['total']} / 100")
    c1.markdown(f"**评级：{score['rating']}**")
    c2.plotly_chart(factor_bar(score), width="stretch")
    st.caption("因子细节：" + "；".join(f"{k}={v}" for k, v in score["detail"].items()))

    st.subheader("技术指标")
    st.plotly_chart(indicator_chart(ind), width="stretch")

    st.subheader("双均线策略回测")
    bt = backtest_ma(df, fast, slow)
    if "error" in bt:
        st.warning(bt["error"])
    else:
        c1, c2 = st.columns([2, 1])
        c1.plotly_chart(nav_chart(bt["nav_df"]), width="stretch")
        with c2:
            st.markdown(f"**策略交易次数：{bt['trades']}**")
            st.dataframe(
                pd.DataFrame({"双均线策略": bt["strategy"], "买入持有": bt["buy_hold"]}).T,
                width="stretch",
            )


# ------------------------------------------------------------------ 主入口
def main() -> None:
    st.sidebar.title("🏦 风控决策解释平台")
    st.sidebar.caption("信用评分卡 + SHAP 可解释分析")

    st.sidebar.subheader("模型参数")
    st.session_state.setdefault("n_bins", 6)
    st.session_state.setdefault("base_points", 600)
    st.session_state.setdefault("target_odds", 50)
    st.session_state.setdefault("pdo", 20)
    st.session_state.setdefault("min_iv", 0.02)

    st.session_state["n_bins"] = st.sidebar.slider("分箱数", 4, 10, st.session_state["n_bins"])
    st.session_state["base_points"] = st.sidebar.number_input("基准分", 300, 800, st.session_state["base_points"])
    st.session_state["target_odds"] = st.sidebar.number_input("基准 odds(好:坏)", 10, 200, st.session_state["target_odds"])
    st.session_state["pdo"] = st.sidebar.number_input("PDO(每翻倍加分)", 10, 50, st.session_state["pdo"])
    st.session_state["min_iv"] = st.sidebar.slider("最小 IV", 0.0, 0.1, st.session_state["min_iv"], 0.01)
    st.sidebar.caption("改动参数后模型将自动重新训练并缓存。")

    page = st.sidebar.radio("功能导航", PAGES)
    st.sidebar.markdown("---")
    st.sidebar.caption("技术栈：Python · scikit-learn · SHAP · Streamlit")

    if page == PAGES[0]:
        page_overview()
    elif page == PAGES[1]:
        page_scorecard()
    elif page == PAGES[2]:
        page_global()
    elif page == PAGES[3]:
        page_local()
    else:
        page_astock()


if __name__ == "__main__":
    main()
