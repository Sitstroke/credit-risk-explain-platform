# -*- coding: utf-8 -*-
"""Streamlit 应用页面级验证（官方 AppTest 框架，无需浏览器）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from streamlit.testing.v1 import AppTest

PAGES = ["📊 数据概览", "🏦 评分卡构建", "🔍 全局解释", "🧑 单客户审批解释", "📈 A 股量化分析"]


def main() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, f"启动异常: {at.exception}"
    print("[OK] 应用启动，默认页渲染无异常")

    # 依次切换到每个页面并验证
    for page in PAGES[1:]:
        at.sidebar.radio[0].set_value(page)
        at.run()
        assert not at.exception, f"页面 {page} 异常: {at.exception}"
        # 评分卡构建页应出现评分卡明细表
        if page == PAGES[1]:
            assert any("评分卡明细表" in str(x.value) for x in at.subheader), "缺少评分卡明细表"
            assert len(at.dataframe) >= 1, "缺少评分卡表格"
        # 全局解释页应有 SHAP 图
        if page == PAGES[2]:
            assert len(at.get("image")) >= 2, "缺少 SHAP 图表"
        # 单客户页应有指标
        if page == PAGES[3]:
            metrics = [m.label for m in at.metric]
            assert "预测违约概率" in metrics and "信用评分" in metrics, "缺少核心指标"
        if page == PAGES[4]:
            assert any("A 股量化分析" in str(x.value) for x in at.header), "缺少 A 股页面标题"
            assert len(at.get("plotly_chart")) >= 2, "缺少 K 线/评分图"
        print(f"[OK] 页面渲染无异常: {page}")

    print("\n✅ Streamlit 全部页面验证通过！")


if __name__ == "__main__":
    main()
