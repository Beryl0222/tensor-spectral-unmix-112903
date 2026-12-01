#!/usr/bin/env python3
"""复测项目命令行入口（兼容隔离模式 ``python -I``）。

``python -I`` 不把当前目录加入 ``sys.path``，而本算子库以工作区目录为
包根，因此入口脚本显式定位项目根后再调用 :mod:`unmix.cli`。

用法::

    python3 -I run_unmix.py run inputs/exchange.json --project line-a \
        --round baseline --ledger ledger.json
    python3 -I run_unmix.py evidence --ledger ledger.json
    python3 -I run_unmix.py compare baseline relight --ledger ledger.json
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from unmix.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
