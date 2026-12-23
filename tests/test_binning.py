# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditrisk.data.schema import FEATURE_COLUMNS, TARGET, SchemaError
from creditrisk.scorecard.binning import fit_bin_spec
from creditrisk.scorecard.model import ScorecardModel


def test_numeric_transform_is_context_independent(raw_df):
    s = raw_df["LIMIT_BAL"]
    y = raw_df[TARGET].to_numpy()
    spec = fit_bin_spec("LIMIT_BAL", s, y, 5)
    full, unknown_full = spec.woe_values(s)
    assert not unknown_full.any()
    for i in (0, 10, 100):
        one, unknown = spec.woe_values(s.iloc[[i]])
        assert one[0] == pytest.approx(full[i], abs=1e-12)
        assert not unknown[0]
    assert spec.edges is not None
    assert spec.edges[0] == float("-inf") and spec.edges[-1] == float("inf")
    assert len(spec.woe) == spec.n_bins == len(spec.counts)


def test_out_of_range_maps_to_end_bins(raw_df):
    spec = fit_bin_spec("AGE", raw_df["AGE"], raw_df[TARGET].to_numpy(), 4)
    idx_low, _ = spec.bin_indices(pd.Series([-1e18]))
    idx_high, _ = spec.bin_indices(pd.Series([1e18]))
    assert int(idx_low[0]) == 0
    assert int(idx_high[0]) == spec.n_bins - 1


def test_constant_feature_single_bin():
    y = np.array([0, 1, 0, 1, 0])
    spec = fit_bin_spec("AGE", pd.Series([30.0] * 5), y, 6)
    assert spec.n_bins == 1
    assert spec.edges == (float("-inf"), float("inf"))
    assert spec.iv == pytest.approx(0.0, abs=1e-12)


def test_unknown_category_is_neutral(raw_df):
    spec = fit_bin_spec("EDUCATION", raw_df["EDUCATION"], raw_df[TARGET].to_numpy(), 4)
    woe, unknown = spec.woe_values(pd.Series([99]))
    assert bool(unknown[0]) is True
    assert woe[0] == 0.0
    _, label = spec.describe(99)
    assert label == "训练集未出现过"


def test_pay_mapping_and_labels(raw_df):
    proc = ScorecardModel.preprocess_features(raw_df)
    assert set(np.unique(proc["PAY_0"])) <= {0, 1, 2}
    spec = fit_bin_spec("PAY_0", proc["PAY_0"], raw_df[TARGET].to_numpy(), 4)
    labels = set(spec.labels)
    assert "正常（≤0）" in labels
    assert "延迟 1 月" in labels
    assert "严重延迟（≥2）" in labels


def test_missing_value_raises(raw_df):
    spec = fit_bin_spec("LIMIT_BAL", raw_df["LIMIT_BAL"], raw_df[TARGET].to_numpy(), 4)
    with pytest.raises(SchemaError):
        spec.woe_values(pd.Series([np.nan]))


def test_category_key_normalizes_int_and_float(raw_df):
    spec = fit_bin_spec("SEX", raw_df["SEX"], raw_df[TARGET].to_numpy(), 4)
    woe_int, unknown_int = spec.woe_values(pd.Series([1]))
    woe_float, unknown_float = spec.woe_values(pd.Series([1.0]))
    assert not unknown_int[0] and not unknown_float[0]
    assert woe_int[0] == pytest.approx(woe_float[0])


def test_all_features_have_specs(raw_df):
    from creditrisk.data.prepare import clean, generate_synthetic_data
    from creditrisk.training import split_dataset

    df = clean(generate_synthetic_data(n=600, seed=11))
    splits = split_dataset(df)
    from creditrisk.scorecard.model import ScorecardParams

    model = ScorecardModel(ScorecardParams(min_iv=0.0)).fit(splits.train_X, splits.train_y)
    assert list(model.bin_specs) == list(FEATURE_COLUMNS)
