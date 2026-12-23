# -*- coding: utf-8 -*-
from __future__ import annotations

import json

import pandas as pd
import pytest

from creditrisk.data.loader import load_dataset, meta_path_for
from creditrisk.data.prepare import (
    OUT_CSV_NAME,
    clean,
    generate_synthetic_data,
    prepare_dataset,
)
from creditrisk.data.schema import FEATURE_COLUMNS, TARGET, SchemaError


def test_clean_drops_id_and_maps_categories():
    raw = generate_synthetic_data(n=200, seed=3)
    assert "ID" in raw.columns
    df = clean(raw)
    assert "ID" not in df.columns
    assert list(df.columns) == list(FEATURE_COLUMNS) + [TARGET]
    assert set(df["EDUCATION"]) <= {1, 2, 3, 4}
    assert set(df["MARRIAGE"]) <= {1, 2, 3}
    assert df[TARGET].dtype.kind in "iu"


def test_clean_renames_target_column():
    raw = generate_synthetic_data(n=100, seed=4).rename(
        columns={TARGET: "default payment next month"}
    )
    df = clean(raw)
    assert TARGET in df.columns


def test_prepare_dataset_synthetic(tmp_path):
    meta = prepare_dataset(tmp_path)
    csv_path = tmp_path / OUT_CSV_NAME
    assert csv_path.exists()
    assert meta["source"] == "synthetic"
    assert meta["seed"] == 42
    assert meta["rows"] == 30000
    assert meta["columns"] == list(FEATURE_COLUMNS) + [TARGET]
    assert meta_path_for(csv_path).exists()

    dataset = load_dataset(csv_path)
    assert dataset.meta is not None and dataset.meta.is_synthetic
    assert dataset.warning is None
    assert dataset.meta.sha256_csv == meta["sha256_csv"]

    # 同一数据目录再次生成：内容与指纹稳定
    meta2 = prepare_dataset(tmp_path)
    assert meta2["sha256_csv"] == meta["sha256_csv"]


def test_prepare_dataset_without_synthetic_allowed(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_dataset(tmp_path, allow_synthetic=False)


def test_loader_warns_when_meta_missing(tmp_path):
    df = clean(generate_synthetic_data(n=200, seed=5))
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    dataset = load_dataset(csv_path)
    assert dataset.meta is None
    assert "未登记" in (dataset.warning or "")


def test_loader_warns_when_sha_mismatch(tmp_path):
    prepare_dataset(tmp_path)
    csv_path = tmp_path / OUT_CSV_NAME
    meta_file = meta_path_for(csv_path)
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["sha256_csv"] = "0" * 64
    meta_file.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    dataset = load_dataset(csv_path)
    assert dataset.meta is None
    assert "不一致" in (dataset.warning or "")


def test_loader_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.csv")


def test_loader_schema_error(tmp_path):
    df = clean(generate_synthetic_data(n=200, seed=6)).drop(columns=["LIMIT_BAL"])
    csv_path = tmp_path / "bad.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with pytest.raises(SchemaError):
        load_dataset(csv_path)


def test_loader_rejects_bad_target(tmp_path):
    df = clean(generate_synthetic_data(n=200, seed=6))
    df.loc[df.index[0], TARGET] = 2
    csv_path = tmp_path / "bad_target.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with pytest.raises(SchemaError):
        load_dataset(csv_path)


def test_validate_missing_values(tmp_path):
    df = clean(generate_synthetic_data(n=200, seed=6))
    df.loc[df.index[0], "AGE"] = float("nan")
    csv_path = tmp_path / "nan.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with pytest.raises(SchemaError):
        load_dataset(csv_path)


def test_prepare_dataset_metadata_roundtrip(tmp_path):
    meta = prepare_dataset(tmp_path)
    stored = json.loads(meta_path_for(tmp_path / OUT_CSV_NAME).read_text(encoding="utf-8"))
    assert stored["source"] == "synthetic"
    assert stored["rows"] == meta["rows"]
    assert isinstance(pd.read_csv(tmp_path / OUT_CSV_NAME).shape[0], int)
