"""分块 CPU 高光谱解混算子库。

模块划分：

* ``model``     —— 交换包解析、有效波段判定、证据摘要
* ``workspace`` —— 工作区单元（cell）预算与分块计划
* ``archive``   —— 按块存取的观测/底谱归档（内存与 numpy 分块文件）
* ``qp``        —— 闭区间 + 总量约束的凸二次规划与 KKT 活动面
* ``levelset``  —— 最优误差附近证据允许集上的极值/区间
* ``fit``       —— 同一批次观测联合拟合（分块累加正规方程）
* ``deploy``    —— 发布资格判定（消费波段、预测范围、真实残差）
* ``adjoint``   —— 配比/重建伴随请求，含不可领取说明
* ``project``   —— 复测项目、旧判断溯源与 JSON 报告

所有数值计算只依赖 NumPy，按交换格式（见 ``交换格式.md``）工作。
"""

from .model import (
    FitCase,
    Record,
    bundle_to_cases,
    digest_bundle,
    effective_mask,
    load_bundle,
)
from .workspace import Workspace, WorkspaceExceeded, plan_blocks
from .fit import FitResult, fit_case
from .levelset import component_intervals, prediction_extreme
from .deploy import evaluate_deployment
from .adjoint import adjoint_request
from .project import ProjectLedger

__all__ = [
    "FitCase",
    "Record",
    "bundle_to_cases",
    "digest_bundle",
    "effective_mask",
    "load_bundle",
    "Workspace",
    "WorkspaceExceeded",
    "plan_blocks",
    "FitResult",
    "fit_case",
    "component_intervals",
    "prediction_extreme",
    "evaluate_deployment",
    "adjoint_request",
    "ProjectLedger",
]
