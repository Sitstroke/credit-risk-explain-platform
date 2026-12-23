# -*- coding: utf-8 -*-
"""演示用审批策略：按违约概率阈值决策，分数刻度变化时保持同一风险口径。"""
from __future__ import annotations

from dataclasses import dataclass

from .scorecard.model import ScoreScale


@dataclass(frozen=True)
class Decision:
    """审批结论。"""

    label: str
    level: str  # pass | review | reject


@dataclass(frozen=True)
class ScoreThresholds:
    """当前评分刻度下对应的分数阈值。"""

    pass_score: float
    review_score: float


@dataclass(frozen=True)
class DecisionPolicy:
    """按 PD 定义的审批策略。

    默认值来自旧版分数阈值（基准刻度 600 分 / odds=50 / PDO=20 下的 650 与 550 分），
    因此在默认刻度下与原逻辑的审批结论一致；调整评分刻度后风险口径不变。
    """

    pass_pd: float
    review_pd: float

    def __post_init__(self) -> None:
        if not (0.0 < float(self.pass_pd) < float(self.review_pd) < 1.0):
            raise ValueError(
                f"PD 阈值需满足 0 < pass_pd < review_pd < 1，当前为 "
                f"{self.pass_pd} / {self.review_pd}"
            )

    @classmethod
    def from_reference_scores(
        cls,
        pass_score: float = 650.0,
        review_score: float = 550.0,
        reference_scale: ScoreScale | None = None,
    ) -> DecisionPolicy:
        scale = reference_scale or ScoreScale()
        if float(pass_score) <= float(review_score):
            raise ValueError("通过阈值必须高于复核阈值")
        return cls(
            pass_pd=float(scale.pd_from_score(pass_score)),
            review_pd=float(scale.pd_from_score(review_score)),
        )

    def decide(self, proba: float) -> Decision:
        """proba 为预测违约概率。"""
        p = float(proba)
        if p <= self.pass_pd:
            return Decision(label="✅ 通过（自动批准）", level="pass")
        if p <= self.review_pd:
            return Decision(label="⚠️ 人工复核", level="review")
        return Decision(label="❌ 拒绝", level="reject")

    def score_thresholds(self, scale: ScoreScale) -> ScoreThresholds:
        """把 PD 阈值换算到给定评分刻度，用于界面展示。"""
        return ScoreThresholds(
            pass_score=float(scale.score_from_pd(self.pass_pd)),
            review_score=float(scale.score_from_pd(self.review_pd)),
        )
