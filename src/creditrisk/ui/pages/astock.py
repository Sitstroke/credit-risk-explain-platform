# -*- coding: utf-8 -*-
"""页面：A 股量化分析（可选模块，进入页面时才导入 akshare 相关代码）。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from creditrisk.ui import components as ui
from creditrisk.viz.charts import factor_bar, indicator_chart, kline_chart, nav_chart
from creditrisk.viz.style import PLOTLY_CONFIG


def render() -> None:
    ui.page_header(
        "MARKET ANALYTICS",
        "A 股量化分析",
        "可选模块：akshare 行情、技术指标、个股多因子评分与双均线策略回测；离线时自动回退模拟行情。",
        meta=[("可选模块", "blue", "chart-candlestick"), ("akshare · 惰性加载", "", "layers")],
        art="market",
    )

    with st.container(key="cr-card-astock-params"):
        ui.card_head("行情与策略参数", "离线时自动回退模拟行情（不写入缓存）")
        c1, c2, c3, c4, c5 = st.columns([1.3, 1.1, 1.1, 0.9, 0.9], gap="small")
        symbol = c1.text_input(
            "股票代码", "600000", key="astock_symbol", help="600000 / sz000001 / sh600000"
        )
        start = c2.text_input("开始日期", "20240101", key="astock_start")
        end = c3.text_input("结束日期", "20241231", key="astock_end")
        fast = int(c4.number_input("快线 MA", 3, 15, 5, key="astock_fast"))
        slow = int(c5.number_input("慢线 MA", 10, 60, 20, key="astock_slow"))

    if slow <= fast:
        ui.callout("danger", "参数错误", "慢线 MA 必须大于快线 MA")
        return

    from creditrisk.astock.backtest import backtest_ma
    from creditrisk.astock.indicators import compute_indicators
    from creditrisk.astock.market_data import fetch_stock_data
    from creditrisk.astock.scoring import stock_score

    try:
        market = fetch_stock_data(symbol, start, end)
    except ValueError as exc:
        ui.callout("danger", "参数或数据校验失败", str(exc))
        return

    df = market.df
    try:
        ind = compute_indicators(df)
        score = stock_score(df)
        bt = backtest_ma(df, fast, slow)
    except ValueError as exc:
        ui.callout("danger", "指标计算失败", str(exc))
        return

    day_range = f"{df['date'].min().date()} ~ {df['date'].max().date()}"
    if "模拟" in market.source:
        ui.callout(
            "warning",
            "模拟行情",
            f"数据来源：{market.source} · 共 {len(df)} 个交易日（{day_range}）；"
            "仅用于演示技术指标与回测流程，不代表真实市场数据。",
        )
    elif market.from_cache:
        ui.callout(
            "info",
            "本地缓存",
            f"数据来源：{market.source}（本次命中本地缓存）· 共 {len(df)} 个交易日（{day_range}）。",
        )
    else:
        ui.callout(
            "success",
            "在线行情",
            f"数据来源：{market.source}（本次拉取）· 共 {len(df)} 个交易日（{day_range}）。",
        )

    last = ind.iloc[-1]
    last_date = pd.to_datetime(last["date"]).strftime("%Y-%m-%d")
    pct = float(last["pct_change"]) if pd.notna(last["pct_change"]) else 0.0
    bt_ok = "error" not in bt
    strategy_return = bt["strategy"]["总收益"] if bt_ok else "—"
    if bt_ok:
        strategy_tone = "danger" if strategy_return.startswith("-") else "positive"
    else:
        strategy_tone = "neutral"
    ui.metric_cards(
        [
            {
                "label": "最新收盘",
                "value": f"{float(last['close']):,.2f}",
                "hint": last_date,
                "icon": "chart-candlestick",
            },
            {
                "label": "当日涨跌",
                "value": f"{pct:+.2f}%",
                "hint": "最近交易日相对前一日",
                "icon": "arrow-up-right" if pct >= 0 else "arrow-down-right",
                "tone": "positive" if pct >= 0 else "danger",
            },
            {
                "label": "综合评分",
                "value": f"{score['total']:.0f} / 100",
                "hint": score["rating"],
                "icon": "sparkles",
            },
            {
                "label": "策略总收益",
                "value": strategy_return,
                "hint": f"买入持有 {bt['buy_hold']['总收益']}" if bt_ok else bt["error"],
                "icon": "shield-check",
                "tone": strategy_tone,
            },
        ]
    )

    with st.container(key="cr-card-kline"):
        ui.card_head("K 线走势", "前复权 · 含 MA5 / MA20 / MA60")
        st.plotly_chart(kline_chart(ind), width="stretch", config=PLOTLY_CONFIG)

    c1, c2 = st.columns([0.9, 1.1], gap="medium")
    with c1, st.container(key="cr-card-factor"):
        ui.card_head("个股多因子评分", "动量 / 趋势 / 波动 / 量能 / 回撤")
        if score["factors"]:
            ui.kv_rows(
                [
                    ("综合评分", f"{score['total']} / 100"),
                    ("评级", score["rating"]),
                ]
            )
            st.plotly_chart(factor_bar(score), width="stretch", config=PLOTLY_CONFIG)
        else:
            ui.callout("warning", "数据不足", score["rating"])
        st.caption("因子细节：" + "；".join(f"{k}={v}" for k, v in score["detail"].items()))
    with c2, st.container(key="cr-card-indicators"):
        ui.card_head("技术指标", "RSI(14) 与 MACD(12,26,9)")
        st.plotly_chart(indicator_chart(ind), width="stretch", config=PLOTLY_CONFIG)

    with st.container(key="cr-card-backtest"):
        ui.card_head("双均线策略回测", f"MA{fast} / MA{slow} · 信号次日生效 · 初始资金 100,000")
        if not bt_ok:
            ui.callout("warning", "无法回测", bt["error"])
        else:
            cc1, cc2 = st.columns([2.1, 1], gap="medium")
            with cc1:
                st.plotly_chart(nav_chart(bt["nav_df"]), width="stretch", config=PLOTLY_CONFIG)
            with cc2:
                ui.formula(f"交易信号次数：{bt['trades']}（金叉买入 / 死叉卖出各计一次）")
                st.dataframe(
                    pd.DataFrame(
                        {"双均线策略": bt["strategy"], "买入持有": bt["buy_hold"]}
                    ).T,
                    width="stretch",
                )
    st.caption(
        "说明：双均线策略在收盘后给出信号、次日生效；历史回测不代表未来表现；模拟行情仅用于演示。"
    )


render()
