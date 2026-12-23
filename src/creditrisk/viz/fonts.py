# -*- coding: utf-8 -*-
"""中文字体设置（无 GUI 环境）。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # 无 GUI 环境下安全绘图
import matplotlib.pyplot as plt  # noqa: E402

FONT_SANS = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "sans-serif"]


def set_chinese_font() -> None:
    """确保中文字体已生效。"""
    plt.rcParams["font.sans-serif"] = list(FONT_SANS)
    plt.rcParams["axes.unicode_minus"] = False


set_chinese_font()
