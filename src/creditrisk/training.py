# -*- coding: utf-8 -*-
"""切分、拟合与评估流水线。

数据集没有时间字段，无法做真正的 OOT（跨时间验证）；这里使用按目标分层的
训练/验证/留出测试切分，并在文档和界面中如实称为“留出测试集”。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from .data.schema import FEATURE_COLUMNS, TARGET, validate_frame
from .explain.risk_explainer import RiskExplainer
from .scorecard.metrics import compute_auc, compute_brier, compute_ks
from .scorecard.model import ScorecardModel, ScorecardParams

SPLIT_NOTE = (
    "数据集没有时间字段，无法进行真正的跨时间验证（OOT）；"
    "本报告使用按目标分层的训练/验证/留出测试切分。"
)


@dataclass(frozen=True)
class SplitConfig:
    train_ratio: float = 0.6
    validation_ratio: float = 0.2
    test_ratio: float = 0.2
    seed: int = 42

    def validate(self) -> None:
        ratios = (self.train_ratio, self.validation_ratio, self.test_ratio)
        if any(float(r) <= 0 for r in ratios):
            raise ValueError(f"切分比例必须为正：{ratios}")
        if abs(sum(ratios) - 1.0) > 1e-9:
            raise ValueError(f"切分比例之和必须为 1：{ratios}")


@dataclass
class DataSplits:
    train_X: pd.DataFrame
    train_y: pd.Series
    validation_X: pd.DataFrame
    validation_y: pd.Series
    test_X: pd.DataFrame
    test_y: pd.Series

    @property
    def sizes(self) -> dict[str, int]:
        return {
            "train": int(len(self.train_X)),
            "validation": int(len(self.validation_X)),
            "test": int(len(self.test_X)),
        }


@dataclass(frozen=True)
class Metrics:
    auc: float
    ks: float
    brier: float
    default_rate: float
    n_selected: int
    iv_total: float


@dataclass(frozen=True)
class EvaluationReport:
    train: Metrics
    validation: Metrics
    test: Metrics
    split: SplitConfig
    split_sizes: dict[str, int]
    notes: str = SPLIT_NOTE


@dataclass
class PipelineBundle:
    params: ScorecardParams
    model: ScorecardModel
    explainer: RiskExplainer
    report: EvaluationReport
    split_config: SplitConfig


def split_dataset(df: pd.DataFrame, config: SplitConfig | None = None) -> DataSplits:
    """按目标分层切分为训练/验证/留出测试。"""
    cfg = config or SplitConfig()
    cfg.validate()
    validate_frame(df, require_target=True)
    X = df.loc[:, list(FEATURE_COLUMNS)].copy()
    y = df[TARGET].astype(int)
    try:
        X_rest, X_test, y_rest, y_test = train_test_split(
            X,
            y,
            test_size=cfg.test_ratio,
            random_state=cfg.seed,
            stratify=y,
        )
        rest_ratio = cfg.train_ratio + cfg.validation_ratio
        val_share = cfg.validation_ratio / rest_ratio
        X_train, X_val, y_train, y_val = train_test_split(
            X_rest,
            y_rest,
            test_size=val_share,
            random_state=cfg.seed,
            stratify=y_rest,
        )
    except ValueError as exc:
        raise ValueError(f"无法完成分层切分（样本过少或类别不足）：{exc}") from exc
    return DataSplits(
        train_X=X_train,
        train_y=y_train,
        validation_X=X_val,
        validation_y=y_val,
        test_X=X_test,
        test_y=y_test,
    )


def evaluate(model: ScorecardModel, X: pd.DataFrame, y: pd.Series | np.ndarray) -> Metrics:
    """在给定数据集上评估（调用方决定是训练/验证/测试集）。"""
    y_arr = np.asarray(y, dtype=int)
    proba = model.predict_proba(X)
    if proba.shape[0] != y_arr.shape[0]:
        raise ValueError("样本数与目标列长度不一致")
    iv_total = float(model.feature_iv_.sum()) if model.feature_iv_ is not None else 0.0
    return Metrics(
        auc=compute_auc(y_arr, proba),
        ks=compute_ks(y_arr, proba),
        brier=compute_brier(y_arr, proba),
        default_rate=float(y_arr.mean()),
        n_selected=len(model.selected_features),
        iv_total=iv_total,
    )


def fit_pipeline(
    df: pd.DataFrame,
    params: ScorecardParams | None = None,
    split_config: SplitConfig | None = None,
    data_sha256: str | None = None,
) -> PipelineBundle:
    """按固定流程训练：分箱/IV/LR 只用训练集，再分别评估三份数据。"""
    params = params or ScorecardParams()
    cfg = split_config or SplitConfig()
    splits = split_dataset(df, cfg)

    model = ScorecardModel(params).fit(splits.train_X, splits.train_y)
    model.metadata_ = {
        "data_sha256": data_sha256,
        "split": asdict(cfg),
        "split_sizes": splits.sizes,
        "sklearn_version": sklearn.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    explainer = RiskExplainer(model, splits.train_X)
    report = EvaluationReport(
        train=evaluate(model, splits.train_X, splits.train_y),
        validation=evaluate(model, splits.validation_X, splits.validation_y),
        test=evaluate(model, splits.test_X, splits.test_y),
        split=cfg,
        split_sizes=splits.sizes,
    )
    return PipelineBundle(
        params=params,
        model=model,
        explainer=explainer,
        report=report,
        split_config=cfg,
    )


def report_to_table(report: EvaluationReport) -> pd.DataFrame:
    """评估报告 -> 界面表格。"""
    names = {
        "train": "训练集",
        "validation": "验证集",
        "test": "留出测试集",
    }
    rows: list[dict[str, Any]] = []
    for key in ("train", "validation", "test"):
        m: Metrics = getattr(report, key)
        rows.append(
            {
                "数据集": names[key],
                "样本数": report.split_sizes.get(key),
                "AUC": round(m.auc, 4),
                "KS": round(m.ks, 4),
                "Brier": round(m.brier, 4),
                "违约率": f"{m.default_rate:.2%}",
            }
        )
    return pd.DataFrame(rows)
