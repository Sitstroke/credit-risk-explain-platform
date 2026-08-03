# -*- coding: utf-8 -*-
"""
SHAP 可解释性模块。

基于评分卡的逻辑回归构建 LinearExplainer，把 SHAP 值换算成
【信用分数影响】（score impact = -factor * SHAP），实现：
  - 全局解释：变量重要性 bar、beeswarm 分布图
  - 局部解释：单个客户 waterfall、分数分解表、自然语言审批说明
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import shap

from data_loader import cn_name
from scorecard import ScorecardModel


class RiskExplainer:
    """评分卡 + SHAP 的可解释性封装。"""

    def __init__(self, scorecard: ScorecardModel, X_background: pd.DataFrame, max_display: int = 15):
        self.scorecard = scorecard
        self.max_display = max_display
        self.X_woe_bg = scorecard.transform_to_woe(X_background)
        self.features = scorecard.selected_features
        self.feature_names_cn = [cn_name(f) for f in self.features]

        # 构造线性解释器（失败时回退到通用 Explainer）
        try:
            self.explainer = shap.LinearExplainer(
                scorecard.model, self.X_woe_bg, feature_perturbation="interventional"
            )
        except Exception:
            self.explainer = shap.Explainer(scorecard.model, self.X_woe_bg)

        self.base_value = float(np.asarray(self.explainer.expected_value).mean())
        # 基准分 = offset - factor * 期望 ln(odds)
        self.base_score = scorecard.offset - scorecard.factor * self.base_value
        self.factor = scorecard.factor

    # ------------------------------------------------------------------ 计算
    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """返回 (n_samples, n_features) 的 SHAP 值（ln(odds) 尺度）。"""
        X_woe = self.scorecard.transform_to_woe(X)
        vals = self.explainer.shap_values(X_woe)
        return np.asarray(vals)

    def score_impacts(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP 值 -> 分数影响（正数 = 推高分数 = 降低风险）。"""
        sv = self.shap_values(X)
        return pd.DataFrame(-self.factor * sv, columns=self.features, index=X.index)

    # ------------------------------------------------------------------ 全局图
    def global_bar_plot(self, X: pd.DataFrame, figsize=(9, 6)):
        """全局变量重要性 bar 图（基于 |SHAP| 均值）。"""
        import matplotlib.pyplot as plt

        sv = self.shap_values(X)
        mean_abs = np.abs(sv).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][: self.max_display]
        labels = [self.feature_names_cn[i] for i in order][::-1]
        values = mean_abs[order][::-1]

        fig, ax = plt.subplots(figsize=figsize)
        ax.barh(labels, values, color="#4C72B0")
        ax.set_title("全局变量重要性（平均 |SHAP|）", fontsize=13)
        ax.set_xlabel("平均 |SHAP 值|（对 ln(odds) 的影响）")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        return fig

    def global_beeswarm(self, X: pd.DataFrame, figsize=(9, 7)):
        """beeswarm 图：展示每个特征对预测的影响方向与分布。"""
        import matplotlib.pyplot as plt

        sv = self.shap_values(X)
        X_woe = self.scorecard.transform_to_woe(X)
        fig, ax = plt.subplots(figsize=figsize)
        shap.summary_plot(
            sv, X_woe, feature_names=self.feature_names_cn, max_display=self.max_display, show=False,
        )
        ax.set_title("SHAP 值分布（红=高值，蓝=低值）", fontsize=13)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------ 局部解释
    def _explanation(self, row: pd.Series) -> shap.Explanation:
        X = row.to_frame().T
        sv = self.shap_values(X)[0]
        X_woe = self.scorecard.transform_to_woe(X).iloc[0]
        return shap.Explanation(
            values=sv,
            base_values=self.base_value,
            data=X_woe.values,
            feature_names=self.feature_names_cn,
        )

    def local_waterfall(self, row: pd.Series, figsize=(10, 7)):
        """单个客户的 waterfall 图（SHAP 基准 -> 最终 ln(odds)）。"""
        import matplotlib.pyplot as plt

        exp = self._explanation(row)
        fig, ax = plt.subplots(figsize=figsize)
        shap.plots.waterfall(exp, max_display=self.max_display, show=False)
        fig.tight_layout()
        return fig

    def local_score_breakdown(self, row: pd.Series) -> pd.DataFrame:
        """单个客户的分数分解表：基准分 + 各特征分数影响 = 最终评分。"""
        X = row.to_frame().T
        impacts = self.score_impacts(X).iloc[0]
        raw = row  # 原始特征值
        rows = []
        for feat in self.features:
            rows.append(
                {
                    "特征": cn_name(feat),
                    "原始值": raw.get(feat, np.nan),
                    "SHAP值": round(float(impacts[feat]) / -self.factor, 4) if self.factor else 0.0,
                    "分数影响": round(float(impacts[feat]), 1),
                }
            )
        df = pd.DataFrame(rows).sort_values("分数影响", key=lambda s: s.abs(), ascending=False)
        return df.reset_index(drop=True)

    def local_text(self, row: pd.Series, proba: float, score: float, top_k: int = 3) -> list[str]:
        """生成面向业务人员的自然语言审批说明。"""
        impacts = self.score_impacts(row.to_frame().T).iloc[0]
        ordered = impacts.abs().sort_values(ascending=False).head(top_k)
        lines: list[str] = []
        lines.append(
            f"该客户预测违约概率为 {proba:.2%}，信用评分 {score:.0f} 分"
            f"（基准分 {self.base_score:.0f} 分）。"
        )
        for feat in ordered.index:
            impact = float(impacts[feat])
            if impact > 0:
                lines.append(
                    f"· {cn_name(feat)}（值={row.get(feat)}）推高评分 {impact:.1f} 分，"
                    f"是【有利】因素。"
                )
            else:
                lines.append(
                    f"· {cn_name(feat)}（值={row.get(feat)}）拉低评分 {abs(impact):.1f} 分，"
                    f"是【风险】因素。"
                )
        return lines
