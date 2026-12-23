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


def markdown_text(at: AppTest) -> str:
    return "\n".join(str(m.value) for m in at.markdown)


def test_default_page_renders():
    at = new_app()
    text = markdown_text(at)
    assert "数据概览" in text
    assert "样本数" in text and "违约率" in text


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
    assert header_text in markdown_text(at), f"{page_file} 缺少标题"


def test_scorecard_page_has_table_and_metrics():
    at = new_app()
    at.switch_page(f"{PAGES_DIR}/scorecard.py")
    at.run()
    assert not at.exception
    text = markdown_text(at)
    assert "样本外评估" in text and "AUC" in text and "KS" in text
    assert len(at.dataframe) >= 2
    assert len(at.get("plotly_chart")) >= 2


def test_global_page_has_images_and_guide():
    at = new_app()
    at.switch_page(f"{PAGES_DIR}/global_explain.py")
    at.run()
    assert not at.exception
    assert len(at.get("image")) >= 2
    assert any("seed=42" in str(c.value) for c in at.caption)
    assert "读图指南" in markdown_text(at)


def test_local_page_has_core_metrics():
    at = new_app()
    at.switch_page(f"{PAGES_DIR}/local_explain.py")
    at.run()
    assert not at.exception
    text = markdown_text(at)
    assert "当前审批结论" in text
    assert "违约概率" in text and "基准分" in text
    assert "分数分解明细" in text
    assert len(at.dataframe) >= 1


def test_local_page_manual_mode_renders():
    at = new_app()
    at.switch_page(f"{PAGES_DIR}/local_explain.py")
    at.run()
    # 分段控件（st.buttonGroup）默认第一个为随机抽取，切到第二个手动输入
    group = at.get("button_group")
    assert len(group) >= 1
    group[0].set_value("手动输入特征").run()
    assert not at.exception
    text = markdown_text(at)
    assert "基本信息" in text and "6 期还款状态" in text


def test_astock_page_offline_renders():
    at = new_app()
    at.switch_page(f"{PAGES_DIR}/astock.py")
    at.run()
    assert not at.exception
    text = markdown_text(at)
    assert "A 股量化分析" in text
    assert "K 线走势" in text
    assert len(at.get("plotly_chart")) >= 2


def test_param_change_rebuilds_without_exception():
    at = new_app()
    at.sidebar.slider[0].set_value(8)
    at.run()
    assert not at.exception
    assert "数据概览" in markdown_text(at)


def test_reset_params_restores_default():
    at = new_app()
    at.sidebar.slider[0].set_value(8)
    at.run()
    assert at.sidebar.slider[0].value == 8
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.sidebar.slider[0].value == 6
