# -*- coding: utf-8 -*-
from __future__ import annotations

import copy

import joblib
import numpy as np
import pytest

from creditrisk.data.schema import FEATURE_COLUMNS, TARGET
from creditrisk.scorecard.model import ScorecardModel, ScorecardParams, ScoreScale


def test_single_row_matches_batch(fitted):
    model, splits = fitted
    X = splits.test_X.iloc[:40]
    p = model.predict_proba(X)
    s = model.predict_score(X)
    comp = model.score_components(X)
    for i in range(5):
        Xi = X.iloc[[i]]
        assert float(model.predict_proba(Xi)[0]) == pytest.approx(p[i], abs=1e-12)
        assert float(model.predict_score(Xi)[0]) == pytest.approx(s[i], abs=1e-9)
        np.testing.assert_allclose(
            model.score_components(Xi).iloc[0].to_numpy(float),
            comp.iloc[i].to_numpy(float),
            atol=1e-12,
        )


def test_numeric_woe_matches_between_single_and_batch(fitted):
    model, splits = fitted
    X = splits.test_X.iloc[:30]
    batch = model.transform_to_woe(X)
    for i in range(3):
        one = model.transform_to_woe(X.iloc[[i]])
        np.testing.assert_allclose(
            one.iloc[0].to_numpy(float), batch.iloc[i].to_numpy(float), atol=1e-12
        )
    numeric_selected = [f for f in model.selected_features if f in ("LIMIT_BAL", "AGE")]
    if numeric_selected:
        assert np.count_nonzero(batch[numeric_selected].to_numpy(float)) > 0


def test_score_identity(fitted):
    model, splits = fitted
    X = splits.test_X.iloc[:30]
    p = model.predict_proba(X)
    s = model.predict_score(X)
    logit = np.log(p / (1 - p))
    assert np.allclose(s, model.scale.offset - model.scale.factor * logit, atol=1e-9)
    base = model.get_base_score()
    assert base == pytest.approx(model.scale.offset - model.scale.factor * model.intercept_)
    assert np.allclose(s, base + model.score_components(X).sum(axis=1).to_numpy())


def test_save_load_roundtrip(fitted, tmp_path):
    model, splits = fitted
    path = tmp_path / "scorecard.joblib"
    model.save(str(path))
    loaded = ScorecardModel.load(str(path))
    np.testing.assert_allclose(
        loaded.predict_proba(splits.test_X.iloc[:20]), model.predict_proba(splits.test_X.iloc[:20])
    )

    bad = tmp_path / "bad.joblib"
    joblib.dump({"not": "a model"}, bad)
    with pytest.raises(ValueError):
        ScorecardModel.load(str(bad))

    old = copy.copy(model)
    old.model_version = 1
    old_path = tmp_path / "old.joblib"
    old.save(str(old_path))
    with pytest.raises(ValueError):
        ScorecardModel.load(str(old_path))


def test_unfitted_raises(params, raw_df):
    model = ScorecardModel(params)
    with pytest.raises(RuntimeError):
        model.predict_proba(raw_df[list(FEATURE_COLUMNS)].iloc[:5])
    with pytest.raises(RuntimeError):
        model.predict_score(raw_df[list(FEATURE_COLUMNS)].iloc[:5])


def test_no_selected_features_raises(raw_df):
    with pytest.raises(ValueError):
        ScorecardModel(ScorecardParams(min_iv=100.0)).fit(
            raw_df[list(FEATURE_COLUMNS)], raw_df[TARGET]
        )


def test_params_validation():
    with pytest.raises(ValueError):
        ScorecardParams(pdo=0).validate()
    with pytest.raises(ValueError):
        ScorecardParams(target_odds=1).validate()
    with pytest.raises(ValueError):
        ScorecardParams(n_bins=1).validate()
    with pytest.raises(ValueError):
        ScorecardParams(min_iv=-0.1).validate()


def test_scale_default_base_point():
    scale = ScoreScale()
    assert float(scale.score_from_pd(1 / 51)) == pytest.approx(600.0, abs=1e-6)
    assert float(scale.score_from_pd(1 / 101)) == pytest.approx(620.0, abs=1e-6)


def test_scorecard_table(fitted):
    model, _ = fitted
    table = model.get_scorecard_table()
    expected = sum(model.bin_specs[f].n_bins for f in model.selected_features)
    assert len(table) == expected
    for col in ("特征", "分箱", "样本数", "违约率", "WOE", "IV", "回归系数", "分数贡献"):
        assert col in table.columns


def test_unseen_category_is_neutral_when_selected(fitted):
    model, splits = fitted
    X = splits.test_X.iloc[[0]].copy()
    X["EDUCATION"] = 99
    woe, report = model.transform_to_woe(X, return_report=True)
    if "EDUCATION" in model.selected_features:
        assert float(woe["EDUCATION"].iloc[0]) == 0.0
        assert report.unknown_categories.get("EDUCATION") == 1
    assert model.predict_proba(X).shape == (1,)


def test_missing_feature_column_raises(fitted):
    model, splits = fitted
    X = splits.test_X.iloc[:2].drop(columns=["LIMIT_BAL"])
    with pytest.raises(ValueError):
        model.predict_proba(X)
