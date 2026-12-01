"""测试引导：把项目根目录加入 ``sys.path``。

隔离模式（``python -I``）忽略 PYTHONPATH，而 ``unittest discover -s tests``
按顶层模块名导入测试，因此各测试文件统一通过本模块定位项目根下的
``unmix`` 包。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
