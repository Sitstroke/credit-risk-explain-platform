# -*- coding: utf-8 -*-
"""个股多因子评分（0-100）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import compute_indicators

FACTOR_CN = {
    "momentum": "动量因子",
    "trend": "趋势因子",
    "volatility": "波动因子",
    "volume": "量能因子",
    "drawdown": "回撤因子",
}

DEFAULT_WEIGHTS = {
    "momentum": 0.30,
    "trend": 0.25,
    "volatility": 0.15,
    "volume": 0.10,
    "drawdown": 0.20,
}


def _insufficient(reason: str = "样本不足，无法评分") -> dict:
    return {
        "total": 0.0,
        "rating": "数据不足",
        "factors": {},
        "detail": {"说明": reason},
    }


def stock_score(df: pd.DataFrame, weights: dict | None = None) -> dict:
    """多因子个股评分（0-100），权重默认：动量 .30 / 趋势 .25 / 波动 .15 / 量能 .10 / 回撤 .20。"""
    weights = dict(weights or DEFAULT_WEIGHTS)
    missing = [k for k in DEFAULT_WEIGHTS if k not in weights]
    if missing:
        raise ValueError(f"缺少因子权重: {missing}")

    d = compute_indicators(df).dropna().reset_index(drop=True)
    if d.empty:
        return _insufficient()

    last = d.iloc[-1]

    def clip_score(x: float) -> float:
        return float(np.clip(x, 0, 100))

    # 动量：近 20 日 / 60 日收益
    r20 = last["close"] / d["close"].iloc[-21] - 1 if len(d) > 21 else 0.0
    r60 = last["close"] / d["close"].iloc[-61] - 1 if len(d) > 61 else r20
    momentum = 50 + 250 * (0.6 * r20 + 0.4 * r60)

    # 趋势：价格相对 MA20 / MA60 的位置与 MA20 斜率
    above_ma20 = 1 if last["close"] > last["ma20"] else 0
    above_ma60 = 1 if last["close"] > last["ma60"] else 0
    slope = (last["ma20"] / d["ma20"].iloc[-6] - 1) if len(d) > 6 else 0.0
    trend = 100 * (0.3 * above_ma20 + 0.3 * above_ma60) + 40 + slope * 800

    # 波动：低波动加分
    vol = float(last["volatility"])
    volatility = clip_score(100 - (vol - 0.15) * 250)

    # 量能：近期量比温和放量加分
    vr = float(last["volume_ratio"])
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
    total = float(sum(factors[k] * float(weights[k]) for k in factors))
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
