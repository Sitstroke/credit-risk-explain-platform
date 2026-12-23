# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import pytest

from creditrisk.data.schema import TARGET
from creditrisk.scorecard.model import ScorecardModel
from creditrisk.training import (
    SplitConfig,
    evaluate,
    fit_pipeline,
    report_to_table,
    split_dataset,
)


def test_split_sizes_and_disjoint(raw_df):
    splits = split_dataset(raw_df)
    assert splits.sizes == {"train": 720, "validation": 240, "test": 240}
    train_idx = set(splits.train_X.index)
    val_idx = set(splits.validation_X.index)
    test_idx = set(splits.test_X.index)
    assert not (train_idx & val_idx) and not (train_idx & test_idx)
    assert not (val_idx & test_idx)
    assert train_idx | val_idx | test_idx == set(raw_df.index)
    # 分层：训练集违约率接近总体
    overall = raw_df[TARGET].mean()
    assert abs(splits.train_y.mean() - overall) < 0.02


def test_fit_uses_train_only(pipeline, raw_df, params):
    splits = split_dataset(raw_df)
    manual = ScorecardModel(params).fit(splits.train_X, splits.train_y)
    assert pipeline.model.selected_features == manual.selected_features
    for feat in manual.selected_features:
        assert pipeline.model.coef_[feat] == pytest.approx(manual.coef_[feat], abs=1e-12)
    assert pipeline.model.intercept_ == pytest.approx(manual.intercept_, abs=1e-12)


def test_report_metrics_match_evaluate(pipeline, raw_df):
    splits = split_dataset(raw_df)
    for name, X, y in (
        ("train", splits.train_X, splits.train_y),
        ("validation", splits.validation_X, splits.validation_y),
        ("test", splits.test_X, splits.test_y),
    ):
        m = evaluate(pipeline.model, X, y)
        r = getattr(pipeline.report, name)
        assert m.auc == pytest.approx(r.auc, abs=1e-12)
        assert m.ks == pytest.approx(r.ks, abs=1e-12)
        assert m.brier == pytest.approx(r.brier, abs=1e-12)
    assert pipeline.report.split_sizes == {"train": 720, "validation": 240, "test": 240}
    assert "OOT" in pipeline.report.notes


def test_split_config_validation():
    with pytest.raises(ValueError):
        SplitConfig(0.5, 0.2, 0.2).validate()
    with pytest.raises(ValueError):
        SplitConfig(train_ratio=0.6, validation_ratio=-0.1, test_ratio=0.5).validate()
    with pytest.raises(ValueError):
        SplitConfig(0.5, 0.5, 0.0).validate()


def test_report_table(pipeline):
    table = report_to_table(pipeline.report)
    assert list(table["数据集"]) == ["训练集", "验证集", "留出测试集"]
    assert {"AUC", "KS", "Brier", "违约率", "样本数"} <= set(table.columns)


def test_no_leakage_from_test_features(raw_df, params):
    """改动测试集特征不应影响模型（分箱/WOE/系数仅来自训练集）。"""
    splits = split_dataset(raw_df)
    flipped = raw_df.copy()
    flipped.loc[splits.test_X.index, "LIMIT_BAL"] = 900000
    b1 = fit_pipeline(raw_df, params=params)
    b2 = fit_pipeline(flipped, params=params)
    assert b1.model.selected_features == b2.model.selected_features
    assert np.allclose(
        b1.model.predict_proba(splits.validation_X.iloc[:20]),
        b2.model.predict_proba(splits.validation_X.iloc[:20]),
    )


def test_insufficient_data_raises():
    from creditrisk.data.prepare import clean, generate_synthetic_data

    df = clean(generate_synthetic_data(n=1, seed=1))
    with pytest.raises(ValueError):
        split_dataset(df)
