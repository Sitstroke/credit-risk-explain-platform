# -*- coding: utf-8 -*-
"""界面素材读取（全部本地化，不访问外部地址）。"""
from __future__ import annotations

import base64
import re
from functools import lru_cache
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def asset_path(rel: str) -> Path:
    return ASSETS_DIR / rel


def read_asset(rel: str) -> str:
    return asset_path(rel).read_text(encoding="utf-8")


@lru_cache(maxsize=64)
def _icon_raw(name: str) -> str:
    return read_asset(f"icons/{name}.svg")


def icon(name: str, size: int = 18) -> str:
    """返回内联 SVG 图标（Lucide，统一 1.9 线宽，currentColor）。"""
    raw = _icon_raw(name)
    svg = re.sub(r"<!--.*?-->", "", raw, flags=re.S).strip()
    svg = svg.replace('width="24"', f'width="{size}"').replace('height="24"', f'height="{size}"')
    svg = svg.replace('stroke-width="2"', 'stroke-width="1.9"')
    svg = svg.replace("<svg", '<svg aria-hidden="true" focusable="false"', 1)
    return svg


@lru_cache(maxsize=1)
def texture_data_uri() -> str:
    """纸纹贴图转成 data URI，供 CSS 变量直接使用。"""
    data = asset_path("textures/paper-fibers.png").read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


@lru_cache(maxsize=1)
def pipeline_svg() -> str:
    return read_asset("hero/pipeline.svg")


@lru_cache(maxsize=1)
def market_svg() -> str:
    return read_asset("hero/market.svg")


def logo_lockup_path() -> str:
    return str(asset_path("brand/logo-lockup.svg"))


def logo_mark_path() -> str:
    return str(asset_path("brand/logo.svg"))


def favicon_path() -> str:
    return str(asset_path("brand/favicon.png"))
