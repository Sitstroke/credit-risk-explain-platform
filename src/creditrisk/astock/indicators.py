# -*- coding: utf-8 -*-
"""技术指标：MA/RSI/MACD/波动率/量比/涨跌幅。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """计算技术指标，返回按日期升序的新数据框。"""
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"行情数据缺少列: {missing}")
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").reset_index(drop=True)
    close = pd.to_numeric(d["close"], errors="coerce")

    for w in (5, 10, 20, 60):
        d[f"ma{w}"] = close.rolling(w).mean()

    # RSI(14) —— Wilder 平滑
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    # 无下跌时 RSI=100；无涨跌时取中性 50
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    d["rsi14"] = rsi

    # MACD(12,26,9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    d["macd_dif"] = dif
    d["macd_dea"] = dea
    d["macd_hist"] = (dif - dea) * 2

    # 20 日年化波动率
    d["volatility"] = close.pct_change().rolling(20).std() * np.sqrt(252)

    # 量比（5 日均量）
    volume = pd.to_numeric(d["volume"], errors="coerce")
    d["volume_ma5"] = volume.rolling(5).mean()
    d["volume_ratio"] = volume / d["volume_ma5"].replace(0, np.nan)

    d["pct_change"] = close.pct_change() * 100
    return d
