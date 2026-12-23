# -*- coding: utf-8 -*-
"""WOE / IV 计算。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WoeStats:
    """各箱的 WOE/IV 统计（下标即箱索引）。"""

    woe: tuple[float, ...]
    counts: tuple[int, ...]
    bad_rates: tuple[float, ...]
    iv: float


def compute_woe_iv(bin_idx: np.ndarray, y: np.ndarray) -> WoeStats:
    """按箱计算 good/bad、WOE、IV。

    WOE = ln(坏占比 / 好占比)，两端各加 0.5 平滑；只对训练集中实际出现的箱统计。
    """
    idx = np.asarray(bin_idx, dtype=int)
    target = np.asarray(y, dtype=float)
    if idx.shape[0] != target.shape[0]:
        raise ValueError("bin_idx 与 y 长度不一致")
    if idx.size == 0:
        raise ValueError("没有可用于分箱统计的样本")
    n_bins = int(idx.max()) + 1
    counts = np.bincount(idx, minlength=n_bins).astype(float)
    bad = np.bincount(idx, weights=target, minlength=n_bins)
    good = counts - bad
    present = counts > 0
    n_present = int(present.sum())

    good_tot = good.sum() + 0.5 * n_present
    bad_tot = bad.sum() + 0.5 * n_present

    woe = np.zeros(n_bins, dtype=float)
    bad_rates = np.zeros(n_bins, dtype=float)
    iv = 0.0
    for i in range(n_bins):
        if not present[i]:
            continue
        g = good[i] + 0.5
        b = bad[i] + 0.5
        good_pct = g / good_tot
        bad_pct = b / bad_tot
        w = float(np.log(bad_pct / good_pct))
        woe[i] = w
        bad_rates[i] = bad[i] / counts[i]
        iv += float((bad_pct - good_pct) * w)

    return WoeStats(
        woe=tuple(float(v) for v in woe),
        counts=tuple(int(v) for v in counts),
        bad_rates=tuple(float(v) for v in bad_rates),
        iv=float(iv),
    )
