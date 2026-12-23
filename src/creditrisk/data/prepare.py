# -*- coding: utf-8 -*-
"""数据准备：UCI xls → 清洗后的 CSV + 来源记录；xls 缺失时回退模拟数据。"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..config import DATA_DIR
from .loader import META_SCHEMA_VERSION, meta_path_for, sha256_file
from .schema import FEATURE_COLUMNS, TARGET, validate_frame

OUT_CSV_NAME = "credit_card_clean.csv"
XLS_CANDIDATES = (
    "default of credit card clients.xls",
    "default_of_credit_card_clients.xls",
)
SYNTHETIC_SEED = 42


def load_raw_xls(paths: Sequence[Path] | None = None) -> pd.DataFrame | None:
    """读取原始 xls 数据；文件不存在或读取失败返回 None。"""
    candidates = [Path(p) for p in paths] if paths else [
        DATA_DIR / name for name in XLS_CANDIDATES
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            return pd.read_excel(path, header=1)
        except Exception:  # 损坏或格式不符时走下一候选/模拟数据
            continue
    return None


def generate_synthetic_data(n: int = 30000, seed: int = SYNTHETIC_SEED) -> pd.DataFrame:
    """模拟数据生成器：无 xls 时回退使用（仅供演示，不代表真实客户）。"""
    rng = np.random.default_rng(seed)
    n = int(n)

    limit_bal = rng.integers(10000, 1000000, n)
    sex = rng.integers(1, 3, n)
    education = rng.choice([1, 2, 3, 4], n, p=[0.15, 0.45, 0.35, 0.05])
    marriage = rng.choice([1, 2, 3], n, p=[0.45, 0.5, 0.05])
    age = rng.integers(21, 65, n)
    pay = rng.integers(-1, 8, size=(n, 6))

    logit = (
        -4.0
        + 0.9 * (pay[:, 0] > 0)
        + 0.6 * (pay[:, 1] > 0)
        + 0.4 * (pay[:, 2] > 0)
        + 0.25 * np.log1p(limit_bal) / 6.0
        - 0.3 * (limit_bal > 300000)
        + 0.2 * (education == 4)
        - 0.15 * np.log(age - 19)
        + rng.normal(0, 1.0, n)
    )
    prob = 1 / (1 + np.exp(-logit))
    default = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame(
        {
            "ID": np.arange(1, n + 1),
            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age,
        }
    )
    for i in range(6):
        df[f"PAY_{i if i == 0 else i + 1}"] = pay[:, i]
        df[f"BILL_AMT{i + 1}"] = rng.integers(0, 200000, n)
        df[f"PAY_AMT{i + 1}"] = rng.integers(0, 150000, n)
    df[TARGET] = default
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """统一列名、删除 ID、归并类别取值、校验字段。"""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"default payment next month": TARGET})
    df = df.drop(columns=["ID"], errors="ignore")
    if TARGET not in df.columns:
        raise ValueError("原始数据缺少目标列 default payment next month")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").astype(int)

    if "EDUCATION" in df.columns:
        df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3]), 4)
    if "MARRIAGE" in df.columns:
        df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2]), 3)

    validate_frame(df, require_target=True)
    ordered = df.loc[:, [*FEATURE_COLUMNS, TARGET]]
    return ordered.reset_index(drop=True)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_manifest(
    csv_path: Path,
    *,
    source: str,
    source_file: str | None,
    seed: int | None,
    df: pd.DataFrame,
) -> dict[str, Any]:
    """写入来源记录（含 CSV 的 sha256）。"""
    meta = {
        "schema_version": META_SCHEMA_VERSION,
        "source": source,
        "source_file": source_file,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "default_rate": float(df[TARGET].mean()),
        "sha256_csv": sha256_file(csv_path),
        "seed": seed,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _atomic_write_text(
        meta_path_for(csv_path), json.dumps(meta, ensure_ascii=False, indent=2)
    )
    return meta


def prepare_dataset(
    data_dir: Path | str | None = None,
    *,
    xls_paths: Sequence[Path] | None = None,
    allow_synthetic: bool = True,
) -> dict[str, Any]:
    """生成 credit_card_clean.csv 与来源记录；返回来源记录。"""
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    root.mkdir(parents=True, exist_ok=True)
    out_csv = root / OUT_CSV_NAME

    candidates = [Path(p) for p in xls_paths] if xls_paths else [
        root / name for name in XLS_CANDIDATES
    ]
    raw = load_raw_xls(candidates)
    if raw is not None:
        df = clean(raw)
        source = "uci_xls"
        source_file = str(next(p for p in candidates if p.exists()).name)
        seed = None
    else:
        if not allow_synthetic:
            raise FileNotFoundError(f"未找到原始 xls 数据: {[str(p) for p in candidates]}")
        df = clean(generate_synthetic_data(seed=SYNTHETIC_SEED))
        source = "synthetic"
        source_file = None
        seed = SYNTHETIC_SEED

    tmp_csv = out_csv.with_name(out_csv.name + ".tmp")
    df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
    os.replace(tmp_csv, out_csv)
    return write_manifest(
        out_csv, source=source, source_file=source_file, seed=seed, df=df
    )


def main() -> int:
    """命令行入口：python scripts/prepare_data.py。"""
    meta = prepare_dataset()
    label = "真实 UCI 数据" if meta["source"] == "uci_xls" else "模拟数据"
    print(f"使用{label}: {meta['rows']} 行 x {len(meta['columns'])} 列")
    print(f"已保存: {DATA_DIR / OUT_CSV_NAME}")
    print(f"违约样本占比: {meta['default_rate']:.2%}")
    return 0
