# -*- coding: utf-8 -*-
"""评分卡模型：分箱 → WOE → IV 筛选 → 逻辑回归 → 评分刻度。

评分刻度约定（可在构造时调整）：
    基准分 base_points = 600 分 对应 odds(好:坏) = 50
    PDO = 20：odds 每翻一倍，评分增加 20 分
    评分公式：score = offset - factor * ln(odds_bad)
                   = offset + factor * ln(odds_good)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from ..data.schema import (
    FEATURE_COLUMNS,
    PAY_COLUMNS,
    SchemaError,
    cn_name,
    map_pay_series,
)
from .binning import BinSpec, fit_bin_spec

LN2 = math.log(2)


@dataclass(frozen=True)
class ScorecardParams:
    """建模参数（不可变，可作为缓存键）。"""

    n_bins: int = 6
    base_points: float = 600.0
    target_odds: float = 50.0
    pdo: float = 20.0
    min_iv: float = 0.02
    random_state: int = 42

    def validate(self) -> None:
        if not (2 <= int(self.n_bins) <= 50):
            raise ValueError(f"分箱数需在 2~50 之间，当前为 {self.n_bins}")
        if float(self.base_points) <= 0:
            raise ValueError("基准分必须大于 0")
        if float(self.target_odds) <= 1:
            raise ValueError("基准 odds(好:坏) 必须大于 1")
        if float(self.pdo) <= 0:
            raise ValueError("PDO 必须大于 0")
        if float(self.min_iv) < 0:
            raise ValueError("最小 IV 不能为负")


@dataclass(frozen=True)
class ScoreScale:
    """评分刻度换算。"""

    base_points: float = 600.0
    target_odds: float = 50.0
    pdo: float = 20.0

    @property
    def factor(self) -> float:
        return float(self.pdo) / LN2

    @property
    def offset(self) -> float:
        return float(self.base_points) - self.factor * math.log(float(self.target_odds))

    def score_from_log_odds(self, log_odds: Any) -> np.ndarray:
        return self.offset - self.factor * np.asarray(log_odds, dtype=float)

    def log_odds_from_score(self, score: Any) -> np.ndarray:
        return (self.offset - np.asarray(score, dtype=float)) / self.factor

    def pd_from_score(self, score: Any) -> np.ndarray:
        return expit(self.log_odds_from_score(score))

    def score_from_pd(self, pd_value: Any) -> np.ndarray:
        p = np.clip(np.asarray(pd_value, dtype=float), 1e-15, 1.0 - 1e-15)
        log_odds = np.log(p / (1.0 - p))
        return self.score_from_log_odds(log_odds)


@dataclass(frozen=True)
class TransformReport:
    """WOE 变换报告：记录训练集未出现过的类别数量。"""

    unknown_categories: dict[str, int] = field(default_factory=dict)

    @property
    def has_unknown(self) -> bool:
        return bool(self.unknown_categories)

    def __bool__(self) -> bool:
        return self.has_unknown


class ScorecardModel:
    """评分卡模型（训练完成后所有预测均只依赖已保存的分箱规则）。"""

    MODEL_VERSION = 2

    def __init__(self, params: ScorecardParams | None = None):
        self.params = params or ScorecardParams()
        self.params.validate()
        self.scale = ScoreScale(
            base_points=float(self.params.base_points),
            target_odds=float(self.params.target_odds),
            pdo=float(self.params.pdo),
        )
        self.model_version = self.MODEL_VERSION
        self.bin_specs: dict[str, BinSpec] = {}
        self.selected_features: list[str] = []
        self.model: LogisticRegression | None = None
        self.feature_iv_: pd.Series | None = None
        self.coef_: dict[str, float] = {}
        self.intercept_: float = 0.0
        self.metadata_: dict[str, Any] = {}

    # ------------------------------------------------------------------ 预处理
    @staticmethod
    def preprocess_features(X: pd.DataFrame) -> pd.DataFrame:
        """校验字段并映射 PAY_*；输入数据不会因行数/上下文改变结果。"""
        if not isinstance(X, pd.DataFrame):
            raise SchemaError("输入必须是 pandas.DataFrame")
        missing = [c for c in FEATURE_COLUMNS if c not in X.columns]
        if missing:
            raise SchemaError(f"缺少特征列: {missing}")
        out = X.loc[:, list(FEATURE_COLUMNS)].copy()
        for c in FEATURE_COLUMNS:
            if out[c].isna().any():
                raise SchemaError(f"特征 {c} 存在缺失值")
            try:
                out[c] = pd.to_numeric(out[c], errors="raise")
            except (ValueError, TypeError) as exc:
                raise SchemaError(f"特征 {c} 含非数值内容") from exc
            if not np.isfinite(out[c].to_numpy(dtype=float)).all():
                raise SchemaError(f"特征 {c} 含无穷值")
        for c in PAY_COLUMNS:
            out[c] = map_pay_series(out[c])
        return out

    # ------------------------------------------------------------------ 训练
    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> ScorecardModel:
        if self.params is None:  # pragma: no cover - 防御性分支
            raise RuntimeError("缺少模型参数")
        self.params.validate()
        X_proc = self.preprocess_features(X)
        if isinstance(y, pd.Series):
            if not y.index.equals(X.index):
                y = y.loc[X.index]
            y_series = y
        else:
            y_series = pd.Series(np.asarray(y), index=X.index)
        if y_series.isna().any():
            raise SchemaError("目标列存在缺失值")
        y_arr = pd.to_numeric(y_series, errors="coerce").to_numpy()
        if np.isnan(y_arr).any() or not np.isin(y_arr, [0, 1]).all():
            raise SchemaError("目标列只能取 0/1")
        y_arr = y_arr.astype(int)
        if len(np.unique(y_arr)) < 2:
            raise ValueError("训练集目标列只有一个类别，无法训练逻辑回归")

        # 1) 分箱 + WOE/IV：只在传入的训练数据上拟合一次
        bin_specs: dict[str, BinSpec] = {}
        for feat in FEATURE_COLUMNS:
            bin_specs[feat] = fit_bin_spec(
                feat, X_proc[feat], y_arr, int(self.params.n_bins)
            )
        self.bin_specs = bin_specs
        self.feature_iv_ = (
            pd.Series({f: s.iv for f, s in bin_specs.items()})
            .sort_values(ascending=False)
            .rename("IV")
        )

        # 2) IV 特征筛选
        selected = [
            f for f in FEATURE_COLUMNS if bin_specs[f].iv >= float(self.params.min_iv)
        ]
        if not selected:
            raise ValueError(
                f"没有特征的 IV 达到阈值 {self.params.min_iv}；请降低最小 IV 或增加分箱数"
            )
        self.selected_features = selected

        # 3) WOE 矩阵 + 逻辑回归
        X_woe = self.transform_to_woe(X_proc)
        lr = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=int(self.params.random_state),
        )
        lr.fit(X_woe, y_arr)
        self.model = lr
        self.coef_ = dict(zip(selected, (float(v) for v in lr.coef_[0]), strict=True))
        self.intercept_ = float(lr.intercept_[0])
        self.metadata_ = {}
        return self

    # ------------------------------------------------------------------ 变换
    def transform_to_woe(
        self, X: pd.DataFrame, *, return_report: bool = False
    ) -> pd.DataFrame | tuple[pd.DataFrame, TransformReport]:
        """把原始特征矩阵映射为 WOE 矩阵（仅入选特征列）。

        预测时按训练阶段保存的 BinSpec 映射，不依赖输入数据的行数或分布。
        """
        if not self.selected_features or not self.bin_specs:
            raise RuntimeError("模型未训练，请先调用 fit()")
        X_proc = self.preprocess_features(X)
        out = pd.DataFrame(index=X_proc.index)
        unknown: dict[str, int] = {}
        for feat in self.selected_features:
            spec = self.bin_specs[feat]
            values, unknown_mask = spec.woe_values(X_proc[feat])
            out[feat] = values
            if unknown_mask.any():
                unknown[feat] = int(unknown_mask.sum())
        if return_report:
            return out, TransformReport(unknown_categories=unknown)
        return out

    def _require_fitted(self) -> LogisticRegression:
        if self.model is None:
            raise RuntimeError("模型未训练，请先调用 fit()")
        return self.model

    # ------------------------------------------------------------------ 预测
    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        """ln(坏 odds) = intercept + Σ coef·WOE。"""
        lr = self._require_fitted()
        X_woe = self.transform_to_woe(X)
        return np.asarray(lr.decision_function(X_woe), dtype=float)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """违约概率。"""
        lr = self._require_fitted()
        X_woe = self.transform_to_woe(X)
        return np.asarray(lr.predict_proba(X_woe)[:, 1], dtype=float)

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """标准信用评分（分数越高风险越低）。"""
        return self.scale.score_from_log_odds(self.decision_function(X))

    def score_components(self, X: pd.DataFrame) -> pd.DataFrame:
        """返回每个入选特征对每个样本的【分数贡献】（-factor * coef * woe）。"""
        self._require_fitted()
        X_woe = self.transform_to_woe(X)
        comp = pd.DataFrame(index=X.index)
        for feat in self.selected_features:
            comp[feat] = -self.scale.factor * self.coef_[feat] * X_woe[feat].to_numpy()
        return comp

    # ------------------------------------------------------------------ 评分卡表
    def get_scorecard_table(self) -> pd.DataFrame:
        """评分卡明细表：特征 | 分箱 | 样本数 | 违约率 | WOE | IV | 回归系数 | 分数贡献。"""
        self._require_fitted()
        rows: list[dict[str, Any]] = []
        for feat in self.selected_features:
            spec = self.bin_specs[feat]
            coef = self.coef_[feat]
            for i, label in enumerate(spec.labels):
                rows.append(
                    {
                        "特征": cn_name(feat),
                        "特征代码": feat,
                        "分箱": label,
                        "样本数": int(spec.counts[i]),
                        "违约率": round(float(spec.bad_rates[i]), 4),
                        "WOE": round(float(spec.woe[i]), 4),
                        "IV": round(float(spec.iv), 4),
                        "回归系数": round(float(coef), 4),
                        "分数贡献": round(
                            float(-self.scale.factor * coef * spec.woe[i]), 1
                        ),
                    }
                )
        return pd.DataFrame(rows)

    def get_base_score(self) -> float:
        """基准分：截距对应的分数。"""
        self._require_fitted()
        return float(self.scale.offset - self.scale.factor * self.intercept_)

    # ------------------------------------------------------------------ 持久化
    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> ScorecardModel:
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise ValueError("文件不是有效的评分卡模型工件，请重新训练")
        if getattr(obj, "model_version", None) != cls.MODEL_VERSION:
            raise ValueError(
                f"模型版本不兼容（文件版本 {getattr(obj, 'model_version', None)}，"
                f"当前版本 {cls.MODEL_VERSION}），请重新训练"
            )
        return obj
