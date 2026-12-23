# -*- coding: utf-8 -*-
"""数据加载与来源记录读取。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import DEFAULT_DATASET
from .schema import validate_frame

META_SUFFIX = ".meta.json"
META_SCHEMA_VERSION = 1


def meta_path_for(csv_path: str | Path) -> Path:
    """数据 CSV 对应的来源记录路径。"""
    p = Path(csv_path)
    return p.with_name(p.name + META_SUFFIX)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class DataMeta:
    """数据来源记录（写入内存的数据指纹）。"""

    schema_version: int
    source: str
    source_file: str | None
    rows: int
    columns: tuple[str, ...]
    default_rate: float
    sha256_csv: str
    seed: int | None
    created_at: str

    @property
    def is_synthetic(self) -> bool:
        return self.source == "synthetic"


@dataclass(frozen=True)
class Dataset:
    """数据框 + 来源记录 + 校验警告。"""

    df: pd.DataFrame
    meta: DataMeta | None
    warning: str | None
    path: Path


def _parse_meta(raw: Any) -> DataMeta | None:
    if not isinstance(raw, dict):
        return None
    try:
        return DataMeta(
            schema_version=int(raw["schema_version"]),
            source=str(raw["source"]),
            source_file=(None if raw.get("source_file") is None else str(raw["source_file"])),
            rows=int(raw["rows"]),
            columns=tuple(str(c) for c in raw["columns"]),
            default_rate=float(raw["default_rate"]),
            sha256_csv=str(raw["sha256_csv"]),
            seed=(None if raw.get("seed") is None else int(raw["seed"])),
            created_at=str(raw["created_at"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def load_dataset(path: str | Path | None = None) -> Dataset:
    """加载清洗后的建模数据，并校验字段与来源记录。"""
    p = Path(path) if path is not None else DEFAULT_DATASET
    if not p.exists():
        raise FileNotFoundError(
            f"数据文件不存在: {p}\n请先运行: python scripts/prepare_data.py 生成数据。"
        )
    df = pd.read_csv(p, encoding="utf-8-sig")
    validate_frame(df, require_target=True)
    df = df.reset_index(drop=True)

    warning: str | None = None
    meta: DataMeta | None = None
    meta_file = meta_path_for(p)
    if not meta_file.exists():
        warning = "数据来源未登记（缺少来源记录文件）。"
    else:
        try:
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = None
        parsed = _parse_meta(raw)
        if parsed is None:
            warning = "数据来源记录无法解析，已忽略。"
        elif parsed.schema_version != META_SCHEMA_VERSION:
            warning = (
                f"数据来源记录版本为 {parsed.schema_version}，当前按版本 "
                f"{META_SCHEMA_VERSION} 读取，已忽略该记录。"
            )
        else:
            digest = sha256_file(p)
            if parsed.sha256_csv != digest or parsed.rows != len(df):
                warning = "数据指纹与来源记录不一致，以当前 CSV 为准。"
            else:
                meta = parsed
    return Dataset(df=df, meta=meta, warning=warning, path=p)


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """兼容旧入口：只返回数据框。"""
    return load_dataset(path).df
