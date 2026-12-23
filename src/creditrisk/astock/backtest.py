# -*- coding: utf-8 -*-
"""双均线策略回测：金叉买入、死叉卖出，信号次日生效。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import compute_indicators


def backtest_ma(
    df: pd.DataFrame, fast: int = 5, slow: int = 20, initial_cash: float = 100000.0
) -> dict:
    """双均线策略回测，返回策略与买入持有对比。"""
    if int(fast) <= 0 or int(slow) <= 0:
        return {"error": "均线周期必须为正"}
    if int(fast) >= int(slow):
        return {"error": "慢线 MA 必须大于快线 MA"}
    if len(df) == 0:
        return {"error": "数据不足，无法回测"}

    d = compute_indicators(df)
    close = pd.to_numeric(d["close"], errors="coerce")
    d = d.assign(
        fast_ma=close.rolling(int(fast)).mean(),
        slow_ma=close.rolling(int(slow)).mean(),
    )
    d = d.dropna(subset=["fast_ma", "slow_ma", "close"]).reset_index(drop=True)
    if len(d) < 2:
        return {"error": "数据不足，无法回测"}

    sig = (d["fast_ma"] > d["slow_ma"]).astype(int)
    signal = sig.diff().fillna(0)  # +1 金叉 / -1 死叉
    position = sig.shift(1).fillna(0)  # 信号次日生效，避免使用当日收盘后信息

    close_ret = d["close"].pct_change().fillna(0.0)
    strat_ret = position * close_ret
    strat_nav = initial_cash * (1 + strat_ret).cumprod()
    bh_nav = initial_cash * (1 + close_ret).cumprod()

    def perf(nav: pd.Series) -> dict:
        ret = float(nav.iloc[-1] / initial_cash - 1)
        n = len(nav)
        ann = (1 + ret) ** (252 / n) - 1 if n > 0 and ret > -1 else -1.0
        daily = nav.pct_change().dropna()
        sharpe = float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0
        curve = pd.concat(
            [pd.Series([initial_cash], dtype=float), nav.reset_index(drop=True)],
            ignore_index=True,
        )
        mdd = float((curve / curve.cummax() - 1).min())
        return {
            "总收益": f"{ret:.2%}",
            "年化收益": f"{ann:.2%}",
            "夏普比率": round(sharpe, 2),
            "最大回撤": f"{mdd:.2%}",
        }

    trades = int((signal != 0).sum())
    return {
        "strategy": perf(strat_nav),
        "buy_hold": perf(bh_nav),
        "nav_df": pd.DataFrame(
            {"date": d["date"], "策略": strat_nav, "买入持有": bh_nav}
        ),
        "trades": trades,
        "fast": int(fast),
        "slow": int(slow),
    }
