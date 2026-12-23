# -*- coding: utf-8 -*-
"""二分类评估指标。"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_ks(y_true: np.ndarray, proba: np.ndarray) -> float:
    """KS = max |累计坏样本占比 - 累计好样本占比|。"""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    n = y_sorted.shape[0]
    n_bad = float(y_sorted.sum())
    n_good = n - n_bad
    if n == 0 or n_bad == 0 or n_good == 0:
        raise ValueError("计算 KS 需要同时包含好/坏样本")
    cum_bad = np.cumsum(y_sorted) / n_bad
    cum_good = np.cumsum(1 - y_sorted) / n_good
    return float(np.max(np.abs(cum_bad - cum_good)))


def compute_brier(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Brier 分数：预测概率与真实标签的均方误差，越小越好。"""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    return float(np.mean((p - y) ** 2))


def compute_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    """ROC AUC；单一类别时给出明确错误。"""
    try:
        return float(roc_auc_score(y_true, proba))
    except ValueError as exc:
        raise ValueError(f"计算 AUC 需要同时包含好/坏样本：{exc}") from exc
