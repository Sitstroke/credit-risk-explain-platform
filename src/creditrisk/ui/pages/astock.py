# -*- coding: utf-8 -*-
"""页面：A 股量化分析（可选模块，进入页面时才导入 akshare 相关代码）。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from creditrisk.viz.charts import (
    factor_bar,
    indicator_chart,
    kline_chart,
    nav_chart,
)


def render() -> None:
    st.header("📈 A 股量化分析")
    st.caption("可选模块：akshare（新浪/东方财富，本地缓存带来源记录）；离线时自动回退为模拟行情（不写入缓存）")

    with st.sidebar.expander("A 股参数", expanded=True):
        symbol = st.text_input("股票代码（600000 / sz000001）", "600000")
        start = st.text_input("开始日期 YYYYMMDD", "20240101")
        end = st.text_input("结束日期 YYYYMMDD", "20241231")
        fast = st.slider("回测快线 MA", 3, 15, 5)
        slow = st.slider("回测慢线 MA", 10, 60, 20)

    if slow <= fast:
        st.error("慢线 MA 必须大于快线 MA")
        return

    from creditrisk.astock.backtest import backtest_ma
    from creditrisk.astock.indicators import compute_indicators
    from creditrisk.astock.market_data import fetch_stock_data
    from creditrisk.astock.scoring import stock_score

    try:
        market = fetch_stock_data(symbol, start, end)
    except ValueError as exc:
        st.error(f"参数或数据校验失败：{exc}")
        return

    df = market.df
    st.info(
        f"数据来源：{market.source}{'（本地缓存）' if market.from_cache else '（本次拉取）'}"
        f" · 共 {len(df)} 个交易日"
        f"（{df['date'].min().date()} ~ {df['date'].max().date()}）"
    )

    try:
        ind = compute_indicators(df)
    except ValueError as exc:
        st.error(f"技术指标计算失败：{exc}")
        return

    st.subheader("K 线图（含均线）")
    st.plotly_chart(kline_chart(ind), width="stretch")

    st.subheader("个股多因子评分（0-100）")
    try:
        score = stock_score(df)
    except ValueError as exc:
        st.error(f"因子评分失败：{exc}")
        return
    if score["factors"]:
        c1, c2 = st.columns([1, 3])
        c1.metric("综合评分", f"{score['total']} / 100")
        c1.markdown(f"**评级：{score['rating']}**")
        c2.plotly_chart(factor_bar(score), width="stretch")
    else:
        st.warning(score["rating"])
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
            st.markdown(f"**交易信号次数：{bt['trades']}**（金叉买入/死叉卖出各计一次）")
            st.dataframe(
                pd.DataFrame({"双均线策略": bt["strategy"], "买入持有": bt["buy_hold"]}).T,
                width="stretch",
            )


render()
