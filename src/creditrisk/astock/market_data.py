# -*- coding: utf-8 -*-
"""A 股行情：拉取、校验、缓存与离线兜底。

设计要点：
  - 股票代码/日期严格校验后才参与缓存文件名，杜绝路径穿越
  - 缓存同时写入 CSV 与 .meta.json，只有带合法来源记录的缓存才可命中
  - 模拟行情不落盘，避免被后续当成真实行情复用
  - 不使用全局 requests 代理改写；akshare 只在调用时导入
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .. import config

_SYMBOL_RE = re.compile(r"^(sh|sz|bj)\d{6}$")
_DATE_RE = re.compile(r"^\d{8}$")
OHLCV_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount"]
CACHE_SCHEMA_VERSION = 1

Provider = Callable[[str, str, str], tuple[pd.DataFrame | None, str | None]]


@dataclass(frozen=True)
class MarketData:
    """行情数据与来源。"""

    df: pd.DataFrame
    source: str
    from_cache: bool
    cache_path: Path | None = None


def normalize_symbol(symbol: str) -> str:
    """归一化为新浪格式：600000 -> sh600000；000001 -> sz000001。"""
    if not isinstance(symbol, str):
        raise ValueError("股票代码必须是字符串")
    s = symbol.strip().lower()
    if s.startswith(("sh", "sz", "bj")):
        if not _SYMBOL_RE.fullmatch(s):
            raise ValueError(f"无法识别的股票代码: {symbol}")
        return s
    if s.isdigit() and len(s) == 6:
        if s.startswith(("6", "9")):
            return "sh" + s
        if s.startswith(("4", "8")):
            return "bj" + s
        return "sz" + s
    raise ValueError(f"无法识别的股票代码: {symbol}")


def validate_date_range(start_date: str, end_date: str) -> tuple[str, str]:
    """校验 YYYYMMDD 日期并确保 start <= end。"""
    cleaned: list[str] = []
    for name, value in (("开始日期", start_date), ("结束日期", end_date)):
        if not isinstance(value, str) or not _DATE_RE.fullmatch(value.strip()):
            raise ValueError(f"{name}格式应为 YYYYMMDD: {value}")
        text = value.strip()
        try:
            datetime.strptime(text, "%Y%m%d")
        except ValueError as exc:
            raise ValueError(f"{name}不是合法日期: {value}") from exc
        cleaned.append(text)
    start, end = cleaned
    if start > end:
        raise ValueError("开始日期不能晚于结束日期")
    return start, end


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"行情数据缺少列: {missing}")
    out = df.loc[:, OHLCV_COLUMNS].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    for c in OHLCV_COLUMNS[1:]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna().sort_values("date").drop_duplicates("date", keep="last")
    out = out.reset_index(drop=True)
    if out.empty:
        raise ValueError("行情数据为空")
    return out


def _generate_synthetic(
    symbol: str, start_date: str, end_date: str, seed: int = 2024
) -> pd.DataFrame:
    """离线兜底：几何布朗运动模拟日线行情（确定性）。"""
    start = datetime.strptime(start_date, "%Y%m%d")
    end = datetime.strptime(end_date, "%Y%m%d")
    dates = pd.bdate_range(start, end)
    if len(dates) == 0:
        raise ValueError("日期区间内没有交易日")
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


# ------------------------------------------------------------------ 数据源
def _fetch_sina(ak, symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    raw = ak.stock_zh_a_daily(
        symbol=symbol, start_date=start_date, end_date=end_date, adjust="qfq"
    )
    if raw is None or raw.empty:
        return None
    return _normalize_ohlcv(raw)


def _fetch_eastmoney(ak, symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    code = symbol[2:]  # 去掉 sh/sz/bj 前缀
    raw = ak.stock_zh_a_hist(
        symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq"
    )
    if raw is None or raw.empty:
        return None
    df = pd.DataFrame(
        {
            "date": raw["日期"],
            "open": raw["开盘"],
            "high": raw["最高"],
            "low": raw["最低"],
            "close": raw["收盘"],
            "volume": raw["成交量"],
            "amount": raw["成交额"],
        }
    )
    return _normalize_ohlcv(df)


def _default_provider(
    symbol: str, start_date: str, end_date: str
) -> tuple[pd.DataFrame | None, str | None, list[str]]:
    try:
        import akshare as ak
    except Exception as exc:  # pragma: no cover - 取决于环境是否安装可选依赖
        return None, None, [f"akshare 不可用：{exc}"]
    reasons: list[str] = []
    for fn, label in (
        (_fetch_sina, "新浪财经（akshare）"),
        (_fetch_eastmoney, "东方财富（akshare）"),
    ):
        try:
            df = fn(ak, symbol, start_date, end_date)
            if df is not None and not df.empty:
                return df, label, reasons
            reasons.append(f"{label} 无数据")
        except Exception as exc:
            reasons.append(f"{label} 失败：{exc}")
    return None, None, reasons


# ------------------------------------------------------------------ 缓存
def _cache_paths(cache_dir: Path, symbol: str, start: str, end: str) -> tuple[Path, Path]:
    stem = f"{symbol}_{start}_{end}"
    csv_path = cache_dir / f"{stem}.csv"
    return csv_path, cache_dir / f"{stem}.csv.meta.json"


def _read_cache(
    csv_path: Path, meta_path: Path, symbol: str, start: str, end: str
) -> MarketData | None:
    if not (csv_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict):
        return None
    if meta.get("schema_version") != CACHE_SCHEMA_VERSION:
        return None
    if (meta.get("symbol"), meta.get("start_date"), meta.get("end_date")) != (
        symbol,
        start,
        end,
    ):
        return None
    source = meta.get("source")
    if not isinstance(source, str) or not source:
        return None
    try:
        df = _normalize_ohlcv(pd.read_csv(csv_path))
    except Exception:
        return None
    return MarketData(df=df, source=source, from_cache=True, cache_path=csv_path)


def _write_cache(csv_path: Path, meta_path: Path, df: pd.DataFrame, meta: dict) -> bool:
    try:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_csv = csv_path.with_name(csv_path.name + ".tmp")
        df.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, csv_path)
        tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
        tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_meta, meta_path)
        return True
    except OSError:
        return False


# ------------------------------------------------------------------ 主入口
def fetch_stock_data(
    symbol: str,
    start_date: str,
    end_date: str,
    *,
    cache_dir: Path | str | None = None,
    offline: bool | None = None,
    provider: Provider | None = None,
) -> MarketData:
    """拉取日线行情（前复权），带缓存与模拟数据兜底。

    返回 MarketData（df, source, from_cache, cache_path）。模拟数据不写缓存。
    """
    symbol_norm = normalize_symbol(symbol)
    start, end = validate_date_range(start_date, end_date)
    root = Path(cache_dir) if cache_dir is not None else config.ASTOCK_CACHE_DIR
    csv_path, meta_path = _cache_paths(root, symbol_norm, start, end)

    cached = _read_cache(csv_path, meta_path, symbol_norm, start, end)
    if cached is not None:
        return cached

    offline_mode = config.astock_offline() if offline is None else bool(offline)
    df: pd.DataFrame | None = None
    source: str | None = None
    reasons: list[str] = []

    if not offline_mode:
        if provider is not None:
            try:
                raw_df, raw_source = provider(symbol_norm, start, end)
                if raw_df is not None and not raw_df.empty:
                    df = _normalize_ohlcv(raw_df)
                    source = raw_source or "自定义数据源"
            except Exception as exc:
                reasons.append(str(exc))
        else:
            df, source, reasons = _default_provider(symbol_norm, start, end)

    if df is None:
        df = _generate_synthetic(symbol_norm, start, end)
        source = "模拟数据（离线模式）" if offline_mode else "模拟数据（在线数据源不可用）"
        return MarketData(df=df, source=source, from_cache=False, cache_path=None)

    meta = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "symbol": symbol_norm,
        "start_date": start,
        "end_date": end,
        "source": source,
        "rows": int(len(df)),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    cache_path: Path | None = None
    if _write_cache(csv_path, meta_path, df, meta):
        cache_path = csv_path
    return MarketData(df=df, source=source or "未知来源", from_cache=False, cache_path=cache_path)
