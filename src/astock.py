# -*- coding: utf-8 -*-
"""
A 股量化分析模块。

数据源策略（按优先级）：
    1. 新浪财经源  ak.stock_zh_a_daily   （本机网络实测可用）
    2. 东方财富源  ak.stock_zh_a_hist    （部分网络环境被屏蔽）
    3. 内置模拟数据（离线兜底，保证平台任何时候可演示）

所有拉取结果缓存到 data/astock_cache/，避免重复请求。

功能：
    - fetch_stock_data  行情拉取 + 缓存
    - compute_indicators 技术指标（MA/RSI/MACD/波动率/量比）
    - stock_score       个股多因子评分（动量/趋势/波动/量能）
    - backtest_ma       双均线策略回测（收益/回撤/夏普）
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "astock_cache"

# 最近一次数据拉取的来源（供界面展示）
LAST_SOURCE: dict = {"source": "-"}

# 禁用 requests 读取系统代理（部分网络环境代理会拦截行情接口）
try:
    import requests

    requests.sessions.Session.trust_env = False
except Exception:  # pragma: no cover
    pass

COLUMNS_CN = {
    "date": "日期",
    "open": "开盘",
    "high": "最高",
    "low": "最低",
    "close": "收盘",
    "volume": "成交量(手)",
    "amount": "成交额",
}


def normalize_symbol(symbol: str) -> str:
    """把用户输入归一化为新浪格式：600000 -> sh600000；000001 -> sz000001。"""
    symbol = symbol.strip().lower()
    if symbol.startswith(("sh", "sz", "bj")):
        return symbol
    if symbol.isdigit() and len(symbol) == 6:
        if symbol.startswith(("6", "9")):
            return "sh" + symbol
        if symbol.startswith(("4", "8")):
            return "bj" + symbol
        return "sz" + symbol
    raise ValueError(f"无法识别的股票代码: {symbol}")


def fetch_stock_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    拉取日线行情（前复权）。

    参数：
        symbol:    600000 / sz000001 / sh600000 均可
        start_date / end_date: YYYYMMDD
    返回：
        DataFrame: date, open, high, low, close, volume, amount
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    symbol_norm = normalize_symbol(symbol)
    cache_file = CACHE_DIR / f"{symbol_norm}_{start_date}_{end_date}.csv"

    if cache_file.exists():
        df = pd.read_csv(cache_file, parse_dates=["date"])
        LAST_SOURCE["source"] = "本地缓存"
        LAST_SOURCE["_from"] = "cache"
        return df
    LAST_SOURCE["_from"] = "network"

    df = _fetch_sina(symbol_norm, start_date, end_date)
    if df is None:
        df = _fetch_eastmoney(symbol_norm, start_date, end_date)
    if df is None:
        df = _generate_synthetic(symbol_norm, start_date, end_date)
        LAST_SOURCE["source"] = "模拟数据（在线数据源不可用）"
        print(f"[astock] 在线数据源均不可用，已使用模拟行情（symbol={symbol_norm}）")
    else:
        LAST_SOURCE["source"] = "akshare 实时行情（新浪/东财）"

    df.to_csv(cache_file, index=False)
    return df


def _fetch_sina(symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    try:
        import akshare as ak

        raw = ak.stock_zh_a_daily(symbol=symbol, start_date=start_date, end_date=end_date, adjust="qfq")
        if raw is None or raw.empty:
            return None
        df = raw.rename(columns={"date": "date"}).copy()
        df = df[["date", "open", "high", "low", "close", "volume", "amount"]].dropna()
        df["date"] = pd.to_datetime(df["date"])
        return df.reset_index(drop=True)
    except Exception:
        return None


def _fetch_eastmoney(symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    try:
        import akshare as ak

        code = symbol[2:]  # 去掉 sh/sz 前缀
        raw = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq")
        if raw is None or raw.empty:
            return None
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(raw["日期"]),
                "open": raw["开盘"],
                "high": raw["最高"],
                "low": raw["最低"],
                "close": raw["收盘"],
                "volume": raw["成交量"],
                "amount": raw["成交额"],
            }
        )
        return df.dropna().reset_index(drop=True)
    except Exception:
        return None


def _generate_synthetic(symbol: str, start_date: str, end_date: str, seed: int = 2024) -> pd.DataFrame:
    """离线兜底：几何布朗运动模拟日线行情。"""
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed + int(symbol[2:]))
    n = len(dates)
    mu, sigma = 0.0004, 0.018
    rets = rng.normal(mu, sigma, n)
    close = 10 * np.exp(np.cumsum(rets))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    volume = rng.integers(200000, 3000000, n).astype(float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "amount": volume * close,
        }
    )


# ------------------------------------------------------------------ 技术指标
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """计算技术指标：MA5/10/20/60、RSI14、MACD、波动率、量比、涨跌幅。"""
    d = df.copy().sort_values("date").reset_index(drop=True)
    close = d["close"]

    for w in (5, 10, 20, 60):
        d[f"ma{w}"] = close.rolling(w).mean()

    # RSI(14) —— Wilder 平滑
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["rsi14"] = 100 - 100 / (1 + rs)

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
    d["volume_ma5"] = d["volume"].rolling(5).mean()
    d["volume_ratio"] = d["volume"] / d["volume_ma5"]

    d["pct_change"] = close.pct_change() * 100
    return d


# ------------------------------------------------------------------ 个股多因子评分
FACTOR_CN = {
    "momentum": "动量因子",
    "trend": "趋势因子",
    "volatility": "波动因子",
    "volume": "量能因子",
    "drawdown": "回撤因子",
}


def stock_score(df: pd.DataFrame, weights: dict | None = None) -> dict:
    """
    多因子个股评分（0-100），参考评分卡"分档打分"思想。
    权重默认：动量 0.30 / 趋势 0.25 / 波动 0.15 / 量能 0.10 / 回撤 0.20。
    """
    if weights is None:
        weights = {"momentum": 0.30, "trend": 0.25, "volatility": 0.15, "volume": 0.10, "drawdown": 0.20}
    d = compute_indicators(df).dropna()
    if d.empty:
        return {"total": 0.0, "rating": "数据不足", "factors": {}, "detail": "样本不足，无法评分"}

    last = d.iloc[-1]

    def clip_score(x: float) -> float:
        return float(np.clip(x, 0, 100))

    # 动量：近 20 日 / 60 日收益（线性映射到 0-100）
    r20 = last["close"] / d["close"].iloc[-21] - 1 if len(d) > 21 else 0.0
    r60 = last["close"] / d["close"].iloc[-61] - 1 if len(d) > 61 else r20
    momentum = 50 + 250 * (0.6 * r20 + 0.4 * r60)

    # 趋势：价格相对 MA20 / MA60 的位置
    above_ma20 = 1 if last["close"] > last["ma20"] else 0
    above_ma60 = 1 if last["close"] > last["ma60"] else 0
    slope = (last["ma20"] / d["ma20"].iloc[-6] - 1) if len(d) > 6 else 0.0
    trend = 100 * (0.3 * above_ma20 + 0.3 * above_ma60) + 40 + slope * 800

    # 波动：低波动加分（年化波动 20% -> 50 分）
    vol = last["volatility"]
    volatility = clip_score(100 - (vol - 0.15) * 250)

    # 量能：近期量比温和放量加分
    vr = last["volume_ratio"]
    volume = clip_score(100 - 60 * abs(vr - 1.1))

    # 回撤：近 60 日最大回撤（回撤越小分越高）
    window = d["close"].iloc[-60:]
    mdd = float((window / window.cummax() - 1).min()) if len(window) > 1 else 0.0
    drawdown = clip_score(100 + mdd * 300)

    factors = {
        "momentum": clip_score(momentum),
        "trend": clip_score(trend),
        "volatility": volatility,
        "volume": volume,
        "drawdown": drawdown,
    }
    total = float(sum(factors[k] * weights[k] for k in factors))
    if total >= 75:
        rating = "优（建议关注/持有）"
    elif total >= 60:
        rating = "良（可持有）"
    elif total >= 45:
        rating = "中（观望）"
    else:
        rating = "差（谨慎/回避）"

    return {
        "total": round(total, 1),
        "rating": rating,
        "factors": {FACTOR_CN[k]: round(v, 1) for k, v in factors.items()},
        "detail": {
            "20日收益": f"{r20:.2%}",
            "60日收益": f"{r60:.2%}",
            "年化波动率": f"{vol:.2%}",
            "量比": f"{vr:.2f}",
            "60日最大回撤": f"{mdd:.2%}",
        },
    }


# ------------------------------------------------------------------ 回测
def backtest_ma(df: pd.DataFrame, fast: int = 5, slow: int = 20, initial_cash: float = 100000.0) -> dict:
    """双均线策略回测：金叉买入、死叉卖出。返回策略与买入持有对比。"""
    d = compute_indicators(df).dropna().reset_index(drop=True)
    if len(d) < slow + 5:
        return {"error": "数据不足，无法回测"}

    fast_ma = f"ma{fast}"
    slow_ma = f"ma{slow}"
    sig = (d[fast_ma] > d[slow_ma]).astype(int)  # 1=持仓(金叉后) 0=空仓
    signal = sig.diff().fillna(0)  # +1 金叉 / -1 死叉
    position = sig  # 当日持仓状态

    # 策略净值
    strat_ret = position.shift(1).fillna(0) * d["close"].pct_change().fillna(0)
    strat_nav = (1 + strat_ret).cumprod() * initial_cash
    bh_nav = (1 + d["close"].pct_change().fillna(0)).cumprod() * initial_cash

    def perf(nav: pd.Series) -> dict:
        ret = float(nav.iloc[-1] / nav.iloc[0] - 1)
        n = len(nav)
        ann = (1 + ret) ** (252 / n) - 1 if n > 0 and ret > -1 else -1.0
        daily = nav.pct_change().dropna()
        sharpe = float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0
        mdd = float((nav / nav.cummax() - 1).min())
        return {"总收益": f"{ret:.2%}", "年化收益": f"{ann:.2%}", "夏普比率": round(sharpe, 2), "最大回撤": f"{mdd:.2%}"}

    trades = int((signal != 0).sum())
    return {
        "strategy": perf(strat_nav),
        "buy_hold": perf(bh_nav),
        "nav_df": pd.DataFrame({"date": d["date"], "策略": strat_nav, "买入持有": bh_nav}),
        "trades": trades,
        "fast": fast,
        "slow": slow,
    }
