# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest

from creditrisk.decision import DecisionPolicy
from creditrisk.scorecard.model import ScoreScale


def test_default_policy_matches_legacy_scores():
    policy = DecisionPolicy.from_reference_scores()
    scale = ScoreScale()
    assert policy.pass_pd == pytest.approx(float(scale.pd_from_score(650.0)))
    assert policy.review_pd == pytest.approx(float(scale.pd_from_score(550.0)))
    assert policy.decide(float(scale.pd_from_score(650.01))).level == "pass"
    assert policy.decide(float(scale.pd_from_score(649.99))).level == "review"
    assert policy.decide(float(scale.pd_from_score(550.01))).level == "review"
    assert policy.decide(float(scale.pd_from_score(549.99))).level == "reject"
    assert policy.decide(0.0).label.startswith("✅")
    assert policy.decide(1.0).label.startswith("❌")


def test_scale_change_keeps_pd_thresholds():
    policy = DecisionPolicy.from_reference_scores()
    for scale in (
        ScoreScale(base_points=700, target_odds=30, pdo=30),
        ScoreScale(base_points=500, target_odds=80, pdo=15),
    ):
        thresholds = policy.score_thresholds(scale)
        assert float(scale.pd_from_score(thresholds.pass_score)) == pytest.approx(
            policy.pass_pd, rel=1e-9
        )
        assert float(scale.pd_from_score(thresholds.review_score)) == pytest.approx(
            policy.review_pd, rel=1e-9
        )
        assert thresholds.pass_score > thresholds.review_score


def test_policy_boundaries():
    policy = DecisionPolicy(pass_pd=0.01, review_pd=0.1)
    assert policy.decide(0.01).level == "pass"
    assert policy.decide(0.0100001).level == "review"
    assert policy.decide(0.1).level == "review"
    assert policy.decide(0.1000001).level == "reject"


def test_invalid_policy_raises():
    with pytest.raises(ValueError):
        DecisionPolicy(pass_pd=0.2, review_pd=0.1)
    with pytest.raises(ValueError):
        DecisionPolicy(pass_pd=0.0, review_pd=0.1)
    with pytest.raises(ValueError):
        DecisionPolicy.from_reference_scores(pass_score=500, review_score=600)
