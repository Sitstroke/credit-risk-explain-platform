# -*- coding: utf-8 -*-
"""中文字体与 Matplotlib 统一风格（无 GUI 环境）。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # 无 GUI 环境下安全绘图
import matplotlib.pyplot as plt  # noqa: E402

FONT_SANS = [
    "SF Pro Text",
    "PingFang SC",
    "HarmonyOS Sans SC",
    "MiSans",
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
    "sans-serif",
]
INK = "#1d1d1f"
MUTED = "#6e6e73"
GRID = "#ececf0"
LINE = "#d2d2d7"


def set_chinese_font() -> None:
    """确保中文字体与统一的 Matplotlib 主题生效。"""
    rc = plt.rcParams
    rc["font.sans-serif"] = list(FONT_SANS)
    rc["font.family"] = "sans-serif"
    rc["axes.unicode_minus"] = False
    rc["text.color"] = INK
    rc["axes.labelcolor"] = MUTED
    rc["axes.edgecolor"] = LINE
    rc["axes.facecolor"] = "#ffffff"
    rc["figure.facecolor"] = "#ffffff"
    rc["savefig.facecolor"] = "#ffffff"
    rc["axes.grid"] = True
    rc["grid.color"] = GRID
    rc["grid.linewidth"] = 0.8
    rc["axes.axisbelow"] = True
    rc["axes.spines.top"] = False
    rc["axes.spines.right"] = False
    rc["axes.titlesize"] = 14
    rc["axes.titleweight"] = "semibold"
    rc["axes.titlecolor"] = INK
    rc["axes.labelsize"] = 11.5
    rc["xtick.color"] = MUTED
    rc["ytick.color"] = MUTED
    rc["xtick.labelsize"] = 11
    rc["ytick.labelsize"] = 11
    rc["legend.frameon"] = False
    rc["legend.fontsize"] = 11
    rc["font.size"] = 12


set_chinese_font()
