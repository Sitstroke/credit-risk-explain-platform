# -*- coding: utf-8 -*-
"""分箱器：训练时记录边界/类别映射，预测时只按已存规则映射。

关键点：分位数只能在训练集上计算一次并保存；预测（单条或批量）不得重新按输入
数据计算分位数，否则同一条记录在不同上下文里会落入不同箱、WOE 失真。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.schema import CATEGORICAL_FEATURES, SchemaError, category_label
from .woe import compute_woe_iv


def _cat_key(value: object) -> str:
    """类别值 -> 规范字符串键（1 与 1.0 统一为 "1"）。"""
    if isinstance(value, (bool, int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            raise SchemaError("类别特征存在缺失值")
        if float(value).is_integer():
            return str(int(value))
        return repr(float(value))
    if value is None:
        raise SchemaError("类别特征存在缺失值")
    return str(value)


def _sort_keys(keys: set[str]) -> list[str]:
    def sort_key(k: str):
        try:
            return (0, float(k), k)
        except ValueError:
            return (1, 0.0, k)

    return sorted(keys, key=sort_key)


def _quantile_edges(values: np.ndarray, n_bins: int) -> tuple[float, ...]:
    """训练值上的等频边界（含 -inf/+inf），重复分位点自动合并。"""
    v = np.asarray(values, dtype=float)
    uniq = np.unique(v)
    k = min(int(n_bins), len(uniq))
    if k <= 1:
        return (float("-inf"), float("inf"))
    qs = np.quantile(v, np.linspace(0.0, 1.0, k + 1)[1:-1])
    interior = sorted({float(q) for q in np.atleast_1d(qs) if np.isfinite(q)})
    return (float("-inf"), *interior, float("inf"))


def _numeric_labels(edges: tuple[float, ...]) -> tuple[str, ...]:
    labels: list[str] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        if lo == float("-inf"):
            labels.append(f"≤ {hi:.6g}")
        elif hi == float("inf"):
            labels.append(f"> {lo:.6g}")
        else:
            labels.append(f"({lo:.6g}, {hi:.6g}]")
    return tuple(labels)


@dataclass(frozen=True)
class BinSpec:
    """单个特征的分箱规则与训练统计（不可变）。"""

    feature: str
    is_categorical: bool
    labels: tuple[str, ...]
    edges: tuple[float, ...] | None
    category_map: dict[str, int] | None
    woe: tuple[float, ...]
    counts: tuple[int, ...]
    bad_rates: tuple[float, ...]
    iv: float

    @property
    def n_bins(self) -> int:
        return len(self.labels)

    # ------------------------------------------------------------------ 映射
    def bin_indices(self, s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """返回 (箱索引数组, 未知类别掩码)。

        数值特征：区间右闭，越界值自然落入首/尾箱。
        类别特征：训练未见过的取值索引为 -1，WOE 按 0.0 中性处理。
        """
        if self.is_categorical:
            if self.category_map is None:
                raise SchemaError(f"类别特征 {self.feature} 缺少类别映射")
            keys = [_cat_key(v) for v in s.tolist()]
            idx = np.array([self.category_map.get(k, -1) for k in keys], dtype=int)
            unknown = idx < 0
            return idx, unknown

        numeric = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        if np.isnan(numeric).any():
            raise SchemaError(f"数值特征 {self.feature} 存在缺失或非数值")
        if self.edges is None:
            raise SchemaError(f"数值特征 {self.feature} 缺少分箱边界")
        interior = np.asarray(self.edges[1:-1], dtype=float)
        if interior.size == 0:
            idx = np.zeros(numeric.shape[0], dtype=int)
        else:
            #  bins: (-inf, e1], (e1, e2], ..., (ek, +inf)
            idx = np.searchsorted(interior, numeric, side="left").astype(int)
        return idx, np.zeros(numeric.shape[0], dtype=bool)

    def woe_values(self, s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """返回 (WOE 数组, 未知类别掩码)；未知类别 WOE=0.0。"""
        idx, unknown = self.bin_indices(s)
        table = np.asarray(self.woe, dtype=float)
        safe = np.clip(idx, 0, table.size - 1)
        values = np.where(unknown, 0.0, table[safe])
        return values.astype(float), unknown

    def describe(self, value: object) -> tuple[str, str]:
        """返回 (原始值展示, 所处分箱标签)。"""
        if self.is_categorical:
            key = _cat_key(value)
            display = category_label(self.feature, key)
        else:
            try:
                display = f"{float(value):g}"
            except (TypeError, ValueError):
                display = str(value)
        idx, unknown = self.bin_indices(pd.Series([value]))
        label = "训练集未出现过" if bool(unknown[0]) else self.labels[int(idx[0])]
        return display, label


def fit_bin_spec(feature: str, s: pd.Series, y: np.ndarray, n_bins: int) -> BinSpec:
    """在训练数据上为单个特征确定分箱并统计 WOE/IV。"""
    target = np.asarray(y, dtype=float)
    if s.shape[0] != target.shape[0]:
        raise SchemaError(f"特征 {feature} 与目标列长度不一致")

    if feature in CATEGORICAL_FEATURES:
        keys = np.array([_cat_key(v) for v in s.tolist()], dtype=object)
        categories = _sort_keys(set(keys.tolist()))
        category_map = {k: i for i, k in enumerate(categories)}
        bin_idx = np.array([category_map[k] for k in keys], dtype=int)
        labels = tuple(category_label(feature, k) for k in categories)
        stats = compute_woe_iv(bin_idx, target)
        return BinSpec(
            feature=feature,
            is_categorical=True,
            labels=labels,
            edges=None,
            category_map=category_map,
            woe=stats.woe,
            counts=stats.counts,
            bad_rates=stats.bad_rates,
            iv=stats.iv,
        )

    numeric = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    if np.isnan(numeric).any():
        raise SchemaError(f"数值特征 {feature} 存在缺失或非数值")
    edges = _quantile_edges(numeric, n_bins)
    interior = np.asarray(edges[1:-1], dtype=float)
    if interior.size == 0:
        bin_idx = np.zeros(numeric.shape[0], dtype=int)
    else:
        bin_idx = np.searchsorted(interior, numeric, side="left").astype(int)
    stats = compute_woe_iv(bin_idx, target)
    return BinSpec(
        feature=feature,
        is_categorical=False,
        labels=_numeric_labels(edges),
        edges=edges,
        category_map=None,
        woe=stats.woe,
        counts=stats.counts,
        bad_rates=stats.bad_rates,
        iv=stats.iv,
    )
