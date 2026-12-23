# -*- coding: utf-8 -*-
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
import shap

from creditrisk.data.schema import FEATURE_COLUMNS


def test_explain_identity(pipeline, raw_df):
    X = raw_df[list(FEATURE_COLUMNS)].iloc[:30]
    expl = pipeline.explainer.explain(X)
    np.testing.assert_allclose(
        expl.score, expl.base_score + expl.score_impacts.sum(axis=1), atol=1e-6
    )
    np.testing.assert_allclose(expl.proba, pipeline.model.predict_proba(X), atol=1e-9)
    np.testing.assert_allclose(expl.score, pipeline.model.predict_score(X), atol=1e-6)
    assert expl.explanations[0].feature_names == pipeline.explainer.feature_names_cn


def test_single_matches_batch(pipeline, raw_df):
    X = raw_df[list(FEATURE_COLUMNS)].iloc[:20]
    batch = pipeline.explainer.explain(X)
    for i in range(3):
        one = pipeline.explainer.explain(X.iloc[[i]])
        np.testing.assert_allclose(one.shap_values[0], batch.shap_values[i], atol=1e-12)
        np.testing.assert_allclose(one.score_impacts[0], batch.score_impacts[i], atol=1e-12)
        np.testing.assert_allclose(one.score[0], batch.score[i], atol=1e-12)


def test_linear_fallback_matches_shap(pipeline, raw_df):
    explainer = pipeline.explainer
    X = raw_df[list(FEATURE_COLUMNS)].iloc[:20]
    X_woe = pipeline.model.transform_to_woe(X)
    np.testing.assert_allclose(
        explainer._linear_shap(X_woe), explainer._shap_from_woe(X_woe), atol=1e-9
    )
    assert explainer.base_value == pytest.approx(explainer._exact_base_value, abs=1e-9)


def test_reason_table_sorted(pipeline, raw_df):
    row = raw_df[list(FEATURE_COLUMNS)].iloc[0]
    expl = pipeline.explainer.explain(row.to_frame().T)
    table = pipeline.explainer.reason_table(expl.explanations[0], row)
    impacts = table["分数影响"].abs().to_numpy()
    assert np.all(np.diff(impacts) <= 0)
    assert {"特征", "原始值", "分箱", "SHAP值", "分数影响"} <= set(table.columns)


def test_reason_items_structure_and_order(pipeline, raw_df):
    from creditrisk.explain.risk_explainer import Reason

    row = raw_df[list(FEATURE_COLUMNS)].iloc[3]
    expl = pipeline.explainer.explain(row.to_frame().T)
    items = pipeline.explainer.reason_items(expl.explanations[0], row, top_k=4)
    assert len(items) == min(4, len(pipeline.model.selected_features))
    assert all(isinstance(item, Reason) for item in items)
    assert np.all(np.diff([abs(i.impact) for i in items]) <= 1e-12)
    for item in items:
        if item.impact > 1e-9:
            assert item.direction == "favorable"
        elif item.impact < -1e-9:
            assert item.direction == "risk"
        else:
            assert item.direction == "neutral"
    all_items = pipeline.explainer.reason_items(expl.explanations[0], row, top_k=None)
    assert len(all_items) == len(pipeline.model.selected_features)


def test_reason_text(pipeline, raw_df):
    row = raw_df[list(FEATURE_COLUMNS)].iloc[1]
    expl = pipeline.explainer.explain(row.to_frame().T)
    top_k = 3
    lines = pipeline.explainer.reason_text(
        expl.explanations[0], row, float(expl.proba[0]), float(expl.score[0]), top_k=top_k
    )
    assert len(lines) == 1 + min(top_k, len(pipeline.model.selected_features))
    assert "违约概率" in lines[0]


def test_reason_text_zero_impact(pipeline, raw_df):
    row = raw_df[list(FEATURE_COLUMNS)].iloc[2]
    k = len(pipeline.model.selected_features)
    zero_expl = shap.Explanation(
        values=np.zeros(k),
        base_values=float(pipeline.explainer.base_value),
        data=np.zeros(k),
        feature_names=pipeline.explainer.feature_names_cn,
    )
    lines = pipeline.explainer.reason_text(zero_expl, row, 0.1, 500.0, top_k=2)
    assert len(lines) == 3
    assert all("对评分无影响" in line for line in lines[1:])


def test_plots_return_figures(pipeline, raw_df):
    X = raw_df[list(FEATURE_COLUMNS)].iloc[:120]
    explainer = pipeline.explainer
    sv = explainer.shap_values(X)
    fig1 = explainer.plot_global_bar_from_values(sv)
    fig2 = explainer.plot_beeswarm_from_values(sv, pipeline.model.transform_to_woe(X))
    expl = explainer.explain(X.iloc[[0]])
    fig3 = explainer.plot_waterfall(expl.explanations[0])
    assert fig1 is not None and fig2 is not None and fig3 is not None
    plt.close("all")


def test_explain_does_not_mutate_state(pipeline, raw_df):
    X = raw_df[list(FEATURE_COLUMNS)].iloc[:5]
    before = pipeline.explainer.explain(X).score_impacts.copy()
    pipeline.explainer.explain(X.iloc[[2]])
    after = pipeline.explainer.explain(X).score_impacts
    np.testing.assert_allclose(before, after, atol=0)
