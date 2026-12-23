# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
PAGES_DIR = "src/creditrisk/ui/pages"


def new_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, f"首屏异常: {at.exception}"
    return at


def test_default_page_renders():
    at = new_app()
    assert any("数据概览" in str(h.value) for h in at.header)
    assert len(at.metric) >= 4


@pytest.mark.parametrize(
    "page_file,header_text",
    [
        ("scorecard.py", "评分卡构建"),
        ("global_explain.py", "全局解释"),
        ("local_explain.py", "单客户审批解释"),
        ("astock.py", "A 股量化分析"),
    ],
)
def test_each_page_renders(page_file, header_text):
    at = new_app()
    at.switch_page(f"{PAGES_DIR}/{page_file}")
    at.run()
    assert not at.exception, f"{page_file} 异常: {at.exception}"
    assert any(header_text in str(h.value) for h in at.header), f"{page_file} 缺少标题"


def test_scorecard_page_has_table_and_metrics():
    at = new_app()
    at.switch_page(f"{PAGES_DIR}/scorecard.py")
    at.run()
    assert not at.exception
    metrics = [m.label for m in at.metric]
    assert "留出测试集 AUC" in metrics and "留出测试集 KS" in metrics
    assert len(at.dataframe) >= 2
    assert len(at.get("plotly_chart")) >= 2


def test_global_page_has_images():
    at = new_app()
    at.switch_page(f"{PAGES_DIR}/global_explain.py")
    at.run()
    assert not at.exception
    assert len(at.get("image")) >= 2
    assert any("seed=42" in str(c.value) for c in at.caption)


def test_local_page_has_core_metrics():
    at = new_app()
    at.switch_page(f"{PAGES_DIR}/local_explain.py")
    at.run()
    assert not at.exception
    metrics = [m.label for m in at.metric]
    assert "预测违约概率" in metrics
    assert "信用评分" in metrics
    assert "基准分" in metrics
    assert len(at.dataframe) >= 1
    assert any("审批结论" in str(m.value) for m in at.markdown)


def test_astock_page_offline_renders():
    at = new_app()
    at.switch_page(f"{PAGES_DIR}/astock.py")
    at.run()
    assert not at.exception
    assert any("A 股量化分析" in str(h.value) for h in at.header)
    assert len(at.get("plotly_chart")) >= 2


def test_param_change_rebuilds_without_exception():
    at = new_app()
    at.sidebar.slider[0].set_value(8)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4
