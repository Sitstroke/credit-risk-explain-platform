# -*- coding: utf-8 -*-
"""路径与运行开关。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
DATA_DIR = ROOT / "data"
DEFAULT_DATASET = DATA_DIR / "credit_card_clean.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
ASTOCK_CACHE_DIR = DATA_DIR / "astock_cache"


def env_flag(name: str, default: bool = False) -> bool:
    """读取布尔型环境变量（1/true/yes/on 为真）。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def astock_offline() -> bool:
    """A 股模块是否禁用在线行情（测试/CI 使用）。"""
    return env_flag("CREDITRISK_ASTOCK_OFFLINE", False)
