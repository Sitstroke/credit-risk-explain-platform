# -*- coding: utf-8 -*-
"""SHAP 可解释性：把 ln(odds) 上的 SHAP 值换算为【信用分数影响】。

  - 分数影响 = -factor * SHAP，正数推高信用分（降低风险）
  - 一次 explain() 同时给出 SHAP 值、分数影响、概率、分数与 waterfall 所需对象
  - 线性模型精确可加：score = 基准分 + Σ分数影响
"""
from __future__ import annotations

import functools
import threading
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from scipy.special import expit

from ..data.schema import cn_name
from ..scorecard.model import ScorecardModel

# pyplot 的当前图形栈是进程级全局状态；Streamlit 多会话并发渲染时需要串行化
_MPL_LOCK = threading.RLock()


def _mpl_locked(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _MPL_LOCK:
            return fn(*args, **kwargs)

    return wrapper


@dataclass(frozen=True)
class Reason:
    """单条解释原因（供界面卡片与文本共用）。"""

    feature: str
    name: str
    display: str
    bin_label: str
    impact: float
    direction: str  # favorable | risk | neutral


@dataclass
class ExplanationSet:
    """一次解释计算的完整结果（按行与输入对齐）。"""

    features: tuple[str, ...]
    index: pd.Index
    shap_values: np.ndarray
    score_impacts: np.ndarray
    base_value: float
    base_score: float
    proba: np.ndarray
    score: np.ndarray
    explanations: list[shap.Explanation]
    unknown_categories: dict[str, int]


class RiskExplainer:
    """评分卡 + SHAP 的可解释性封装。"""

    def __init__(self, scorecard: ScorecardModel, X_background: pd.DataFrame, max_display: int = 15):
        if scorecard.model is None:
            raise RuntimeError("评分卡模型未训练，无法构建解释器")
        self.scorecard = scorecard
        self.max_display = int(max_display)
        self.features: tuple[str, ...] = tuple(scorecard.selected_features)
        self.feature_names_cn: list[str] = [cn_name(f) for f in self.features]
        self.factor = float(scorecard.scale.factor)

        self.X_woe_bg = scorecard.transform_to_woe(X_background)
        self._coef = np.array([scorecard.coef_[f] for f in self.features], dtype=float)
        self._mean_bg = self.X_woe_bg.to_numpy(dtype=float).mean(axis=0)
        self._exact_base_value = float(
            scorecard.intercept_ + float(np.dot(self._coef, self._mean_bg))
        )
        self._explainer = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # 用全部训练背景（默认会截到 100 条，导致基准值随子样本波动）
                masker = shap.maskers.Independent(
                    self.X_woe_bg, max_samples=int(len(self.X_woe_bg))
                )
                candidate = shap.LinearExplainer(
                    scorecard.model,
                    masker,
                    feature_perturbation="interventional",
                )
                expected = float(np.mean(np.asarray(candidate.expected_value, dtype=float)))
            self._explainer = candidate
            self.base_value = expected
        except Exception:  # pragma: no cover - 依赖库异常时走解析式回退
            self.base_value = self._exact_base_value

        # 基准分 = offset - factor * 期望 ln(odds)
        self.base_score = float(scorecard.scale.score_from_log_odds(self.base_value))

    # ------------------------------------------------------------------ 计算
    def _linear_shap(self, X_woe: pd.DataFrame) -> np.ndarray:
        """线性模型的解析 SHAP：coef * (x - mean_bg)。"""
        values = X_woe.to_numpy(dtype=float)
        return (values - self._mean_bg) * self._coef

    def _shap_from_woe(self, X_woe: pd.DataFrame) -> np.ndarray:
        if self._explainer is not None:
            try:
                vals = self._explainer.shap_values(X_woe)
                arr = np.asarray(vals, dtype=float)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                if arr.shape == X_woe.shape:
                    return arr
            except Exception:  # pragma: no cover - 运行期回退
                pass
        return self._linear_shap(X_woe)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """返回 (n_samples, n_features) 的 SHAP 值（ln(odds) 尺度）。"""
        X_woe = self.scorecard.transform_to_woe(X)
        return self._shap_from_woe(X_woe)

    def score_impacts(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP 值 -> 分数影响（正数 = 推高分数 = 降低风险）。"""
        sv = self.shap_values(X)
        return pd.DataFrame(-self.factor * sv, columns=list(self.features), index=X.index)

    def explain(self, X: pd.DataFrame) -> ExplanationSet:
        """一次算齐：SHAP、分数影响、概率、分数、逐条 Explanation。"""
        X_woe, report = self.scorecard.transform_to_woe(X, return_report=True)
        sv = self._shap_from_woe(X_woe)
        log_odds = self.base_value + sv.sum(axis=1)
        proba = expit(log_odds)
        score = self.scorecard.scale.score_from_log_odds(log_odds)
        impacts = -self.factor * sv
        explanations = [
            shap.Explanation(
                values=sv[i],
                base_values=self.base_value,
                data=X_woe.iloc[i].to_numpy(dtype=float),
                feature_names=self.feature_names_cn,
            )
            for i in range(sv.shape[0])
        ]
        return ExplanationSet(
            features=self.features,
            index=X.index,
            shap_values=sv,
            score_impacts=impacts,
            base_value=self.base_value,
            base_score=self.base_score,
            proba=np.asarray(proba, dtype=float),
            score=np.asarray(score, dtype=float),
            explanations=explanations,
            unknown_categories=dict(report.unknown_categories),
        )

    def describe(self, feature: str, value: object) -> tuple[str, str]:
        """原始值 -> (展示值, 分箱语义标签)。"""
        return self.scorecard.bin_specs[feature].describe(value)

    # ------------------------------------------------------------------ 全局图
    @_mpl_locked
    def plot_global_bar_from_values(self, sv: np.ndarray, figsize: tuple[float, float] = (9, 6)):
        """全局变量重要性 bar 图（基于 |SHAP| 均值）。"""
        import matplotlib.pyplot as plt

        from ..viz.fonts import set_chinese_font

        set_chinese_font()

        values = np.asarray(sv, dtype=float)
        mean_abs = np.abs(values).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][: self.max_display]
        labels = [self.feature_names_cn[i] for i in order][::-1]
        vals = mean_abs[order][::-1]
        fig, ax = plt.subplots(figsize=figsize)
        ax.barh(labels, vals, color="#0071e3", height=0.58)
        ax.set_title("全局变量重要性（平均 |SHAP|）", fontsize=13, fontweight=600)
        ax.set_xlabel("平均 |SHAP 值|（对 ln(odds) 的影响）")
        ax.grid(axis="x", alpha=0.35)
        ax.grid(axis="y", visible=False)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)
        fig.tight_layout()
        return fig

    def global_bar_plot(self, X: pd.DataFrame, figsize: tuple[float, float] = (9, 6)):
        """全局变量重要性 bar 图（直接传入样本）。"""
        return self.plot_global_bar_from_values(self.shap_values(X), figsize=figsize)

    @_mpl_locked
    def plot_beeswarm_from_values(self, sv: np.ndarray, X_woe: pd.DataFrame, figsize=(9, 7)):
        """beeswarm 图：每个特征对预测的影响方向与分布。"""
        import matplotlib.pyplot as plt

        from ..viz.fonts import set_chinese_font

        set_chinese_font()

        from matplotlib.colors import LinearSegmentedColormap

        values = np.asarray(sv, dtype=float)
        cmap = LinearSegmentedColormap.from_list("cr_risk", ["#0071e3", "#d9d9de", "#ff375f"])
        plt.figure(figsize=figsize)
        shap.summary_plot(
            values,
            X_woe,
            feature_names=self.feature_names_cn,
            max_display=self.max_display,
            cmap=cmap,
            show=False,
        )
        ax = plt.gca()
        ax.set_title("SHAP 值分布（红=高值，蓝=低值）", fontsize=13, fontweight=600)
        fig = plt.gcf()
        fig.tight_layout()
        return fig

    def global_beeswarm(self, X: pd.DataFrame, figsize=(9, 7)):
        """beeswarm 图（直接传入样本）。"""
        sv = self.shap_values(X)
        X_woe = self.scorecard.transform_to_woe(X)
        return self.plot_beeswarm_from_values(sv, X_woe, figsize=figsize)

    # ------------------------------------------------------------------ 局部解释
    @_mpl_locked
    def plot_waterfall(self, explanation: shap.Explanation, figsize=(10, 7)):
        """单个客户的 waterfall 图（SHAP 基准 -> 最终 ln(odds)）。"""
        import matplotlib.pyplot as plt

        from ..viz.fonts import set_chinese_font

        set_chinese_font()

        plt.figure(figsize=figsize)
        shap.plots.waterfall(explanation, max_display=self.max_display, show=False)
        fig = plt.gcf()
        fig.tight_layout()
        return fig

    def reason_table(self, explanation: shap.Explanation, raw_row: pd.Series) -> pd.DataFrame:
        """单个客户的分数分解表，按 |分数影响| 降序。"""
        shap_vals = np.asarray(explanation.values, dtype=float)
        impacts = -self.factor * shap_vals
        rows = []
        for i, feat in enumerate(self.features):
            display, label = self.describe(feat, raw_row[feat])
            rows.append(
                {
                    "特征": cn_name(feat),
                    "原始值": display,
                    "分箱": label,
                    "SHAP值": round(float(shap_vals[i]), 4),
                    "分数影响": round(float(impacts[i]), 1),
                }
            )
        df = pd.DataFrame(rows)
        return df.sort_values("分数影响", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

    def reason_items(
        self,
        explanation: shap.Explanation,
        raw_row: pd.Series,
        top_k: int | None = 3,
    ) -> list[Reason]:
        """结构化的原因列表，按 |分数影响| 降序（top_k=None 表示全部）。"""
        shap_vals = np.asarray(explanation.values, dtype=float)
        impacts = -self.factor * shap_vals
        order = np.argsort(-np.abs(impacts), kind="mergesort")
        if top_k is not None:
            order = order[: min(int(top_k), len(self.features))]
        items: list[Reason] = []
        for i in order:
            feat = self.features[i]
            impact = float(impacts[i])
            display, label = self.describe(feat, raw_row[feat])
            if impact > 1e-9:
                direction = "favorable"
            elif impact < -1e-9:
                direction = "risk"
            else:
                direction = "neutral"
            items.append(
                Reason(
                    feature=feat,
                    name=cn_name(feat),
                    display=display,
                    bin_label=label,
                    impact=impact,
                    direction=direction,
                )
            )
        return items

    def reason_text(
        self,
        explanation: shap.Explanation,
        raw_row: pd.Series,
        proba: float,
        score: float,
        top_k: int = 3,
    ) -> list[str]:
        """面向业务人员的自然语言说明（按 |分数影响| 取前 top_k 个）。"""
        lines = [
            f"该客户预测违约概率为 {proba:.2%}，信用评分 {score:.0f} 分"
            f"（基准分 {self.base_score:.0f} 分）。"
        ]
        for reason in self.reason_items(explanation, raw_row, top_k=top_k):
            detail = (
                f"{reason.name}（{reason.display}）"
                if reason.display == reason.bin_label
                else f"{reason.name}（{reason.display}，{reason.bin_label}）"
            )
            if reason.direction == "favorable":
                lines.append(f"· {detail}推高评分 {reason.impact:.1f} 分，是【有利】因素。")
            elif reason.direction == "risk":
                lines.append(f"· {detail}拉低评分 {abs(reason.impact):.1f} 分，是【风险】因素。")
            else:
                lines.append(f"· {detail}对评分无影响（0.0 分）。")
        return lines
