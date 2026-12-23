# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch):
    """所有测试禁用 A 股联网。"""
    monkeypatch.setenv("CREDITRISK_ASTOCK_OFFLINE", "1")


@pytest.fixture(scope="session")
def raw_df():
    from creditrisk.data.prepare import clean, generate_synthetic_data

    return clean(generate_synthetic_data(n=1200, seed=7))


@pytest.fixture(scope="session")
def params():
    from creditrisk.scorecard.model import ScorecardParams

    return ScorecardParams(n_bins=4, min_iv=0.0)


@pytest.fixture(scope="session")
def fitted(raw_df, params):
    from creditrisk.scorecard.model import ScorecardModel
    from creditrisk.training import split_dataset

    splits = split_dataset(raw_df)
    model = ScorecardModel(params).fit(splits.train_X, splits.train_y)
    return model, splits


@pytest.fixture(scope="session")
def pipeline(raw_df, params):
    from creditrisk.training import fit_pipeline

    return fit_pipeline(raw_df, params=params)
