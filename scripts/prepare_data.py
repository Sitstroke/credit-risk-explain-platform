# -*- coding: utf-8 -*-
"""数据准备脚本：UCI xls → data/credit_card_clean.csv + 来源记录。

用法：
    python scripts/prepare_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from creditrisk.data.prepare import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
