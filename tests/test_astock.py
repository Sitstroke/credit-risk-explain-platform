# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditrisk.astock.backtest import backtest_ma
from creditrisk.astock.indicators import compute_indicators
from creditrisk.astock.market_data import (
    fetch_stock_data,
    normalize_symbol,
    validate_date_range,
)
from creditrisk.astock.scoring import stock_score


def make_bars(periods: int = 200, start: str = "2023-01-02", step: float = 0.002) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=periods)
    close = 10.0 * (1 + step) ** np.arange(periods)
    volume = np.full(periods, 1_000_000.0)
    return pd.DataFrame(
        {
            "date": dates,
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": volume,
            "amount": volume * close,
        }
    )


def test_normalize_symbol():
    assert normalize_symbol("600000") == "sh600000"
    assert normalize_symbol("000001") == "sz000001"
    assert normalize_symbol("sh600000") == "sh600000"
    assert normalize_symbol("SZ000001") == "sz000001"
    assert normalize_symbol("bj430047") == "bj430047"


@pytest.mark.parametrize(
    "bad", ["sh../../x", "../../etc/passwd", "sh60000", "60000x", "abc", "", "sz1234567"]
)
def test_normalize_symbol_rejects_invalid(bad):
    with pytest.raises(ValueError):
        normalize_symbol(bad)


@pytest.mark.parametrize(
    "start,end",
    [("2024-01-01", "20240102"), ("20240230", "20240301"), ("20240201", "20240101"), ("2024011", "20240102")],
)
def test_validate_date_range_rejects_invalid(start, end):
    with pytest.raises(ValueError):
        validate_date_range(start, end)


def test_validate_date_range_ok():
    assert validate_date_range("20240101", "20241231") == ("20240101", "20241231")


def test_offline_synthetic_not_cached(tmp_path):
    md = fetch_stock_data("600000", "20240101", "20240201", cache_dir=tmp_path, offline=True)
    assert md.from_cache is False
    assert "模拟" in md.source
    assert md.cache_path is None
    assert list(tmp_path.glob("*")) == []
    md2 = fetch_stock_data("600000", "20240101", "20240201", cache_dir=tmp_path, offline=True)
    pd.testing.assert_frame_equal(md.df, md2.df)


def test_provider_cache_roundtrip_and_meta(tmp_path):
    calls = {"n": 0}

    def provider(symbol, start, end):
        calls["n"] += 1
        return make_bars(120), "测试数据源"

    first = fetch_stock_data(
        "600000", "20240101", "20240630", cache_dir=tmp_path, offline=False, provider=provider
    )
    assert first.from_cache is False
    assert first.source == "测试数据源"
    assert first.cache_path is not None and first.cache_path.exists()
    meta_path = first.cache_path.with_name(first.cache_path.name + ".meta.json")
    assert meta_path.exists()
    assert calls["n"] == 1

    second = fetch_stock_data(
        "600000", "20240101", "20240630", cache_dir=tmp_path, offline=False, provider=provider
    )
    assert second.from_cache is True
    assert second.source == "测试数据源"
    assert calls["n"] == 1
    pd.testing.assert_frame_equal(first.df, second.df)

    # 来源记录缺失时缓存不可信，应重新拉取
    meta_path.unlink()
    third = fetch_stock_data(
        "600000", "20240101", "20240630", cache_dir=tmp_path, offline=False, provider=provider
    )
    assert third.from_cache is False
    assert calls["n"] == 2


def test_indicator_columns_and_ranges():
    ind = compute_indicators(make_bars(200))
    for col in ("ma5", "ma10", "ma20", "ma60", "rsi14", "macd_dif", "macd_dea", "macd_hist", "volatility", "volume_ratio"):
        assert col in ind.columns
    rsi = ind["rsi14"].dropna()
    assert ((rsi >= 0) & (rsi <= 100)).all()
    assert np.isfinite(ind["volume_ratio"].dropna()).all()


def test_stock_score_structure():
    score = stock_score(make_bars(150))
    assert set(score) == {"total", "rating", "factors", "detail"}
    assert isinstance(score["detail"], dict) and len(score["detail"]) > 0
    assert len(score["factors"]) == 5
    assert 0 <= score["total"] <= 100


def test_stock_score_insufficient_is_structured():
    score = stock_score(make_bars(10))
    assert score["rating"] == "数据不足"
    assert score["factors"] == {}
    assert isinstance(score["detail"], dict)


def test_backtest_rejects_bad_params():
    assert "error" in backtest_ma(make_bars(100), fast=20, slow=10)
    assert "error" in backtest_ma(make_bars(10), fast=5, slow=20)


def test_backtest_signal_next_day_and_baseline():
    periods = 160
    dates = pd.bdate_range("2023-01-02", periods=periods)
    close = np.concatenate([np.linspace(20, 10, 80), np.linspace(10, 40, 80)])
    df = pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(periods, 1_000_000.0),
            "amount": close * 1_000_000.0,
        }
    )
    bt = backtest_ma(df, fast=5, slow=20, initial_cash=100000.0)
    assert "error" not in bt
    nav = bt["nav_df"]["策略"].to_numpy()
    assert nav[0] == pytest.approx(100000.0)

    # 重新构造对齐后的序列，定位金叉日
    ind = compute_indicators(df)
    d = ind.assign(
        fast_ma=ind["close"].rolling(5).mean(), slow_ma=ind["close"].rolling(20).mean()
    ).dropna(subset=["fast_ma", "slow_ma", "close"]).reset_index(drop=True)
    sig = (d["fast_ma"] > d["slow_ma"]).astype(int)
    changes = sig.diff().fillna(0).to_numpy()
    cross = [int(i) for i in np.flatnonzero(changes == 1)]
    assert cross, "构造的数据应出现金叉"
    c = cross[0]
    assert nav[c] == pytest.approx(nav[c - 1])  # 当日仍空仓
    assert nav[c + 1] / nav[c] - 1 == pytest.approx(
        d["close"].iloc[c + 1] / d["close"].iloc[c] - 1
    )
    assert bt["trades"] == int((changes != 0).sum())


def test_backtest_steady_uptrend_baseline():
    df = make_bars(120, step=0.003)
    bt = backtest_ma(df, fast=5, slow=20)
    assert "error" not in bt
    ind = compute_indicators(df)
    d = ind.assign(
        fast_ma=ind["close"].rolling(5).mean(), slow_ma=ind["close"].rolling(20).mean()
    ).dropna(subset=["fast_ma", "slow_ma", "close"]).reset_index(drop=True)
    expected = 100000.0 * d["close"].iloc[-1] / d["close"].iloc[0] - 100000.0
    nav_last = float(bt["nav_df"]["策略"].iloc[-1])
    assert nav_last - 100000.0 == pytest.approx(expected, rel=1e-9)
