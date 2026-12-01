# 多光源物料分块 CPU 解混算子库

合成底谱在部分波段上可区分，两个台架会对同一批物料在不同照明下送出观测；
更换光源可能恰好丢掉区分两种成分的波段。本库提供**分拣（部署）与训练
（伴随导数）共用**的可调用 CPU 分块解混算子，按 [交换格式](交换格式.md)
工作，只依赖 Python 3.11 与 NumPy 2.2.6。

## 解决的问题

- 同一批混合物料在多种照明下扫描，模型从不同波段推断**共享的一份配比**；
- 失效波段（权重非正、照明消光、零衰减）不提供辨别力，能保持小残差不代表
  每种成分已被辨识；
- 工作区容不下整批观测与波段系数，算子按“记录 × 波段块”流式存取；
- 训练若对任意可行配比求导，会把无法区分的成分推向端点——本库只在请求于
  当前最优面上具有**稳定一阶响应**时才发放伴随。

## 模块结构

| 模块 | 职责 |
| --- | --- |
| `unmix/model.py` | 交换包解析、有效波段判定（正权重 × 未消光 × 非零衰减）、溯源摘要 |
| `unmix/workspace.py` | 工作区 cell 预算账本与分块计划，超限即 `WorkspaceExceeded` |
| `unmix/archive.py` | 分块归档：内存版与 numpy 分块文件版，逐块加载、同接口 |
| `unmix/qp.py` | 闭区间 + 总量约束的凸 QP（活动集为主、枚举活动面兜底）与 KKT 零空间 |
| `unmix/levelset.py` | 最优误差 + `fit_allowance` 允许集上的配比/预测极值区间 |
| `unmix/fit.py` | 同一批次观测联合拟合，分块累加正规方程 `H=ΣAᵀWA`、`f=-ΣAᵀWy` |
| `unmix/deploy.py` | 发布资格：消费波段、预测范围、真实加权 L2 残差 |
| `unmix/adjoint.py` | 配比/重建伴随请求，含不可领取原因（零空间、弱活动约束切换） |
| `unmix/project.py` | 复测项目账本、轮次溯源摘要、证据状态与轮次对比 |
| `unmix/cli.py` | 命令行入口（经 `run_unmix.py` 调用以兼容 `python -I`） |

## 关键判定规则

- **有效波段**：`weights > 0` 且照明 `multipliers > 0` 且 `atten != 0`。
- **证据区间**：约束内且半平方损失不超过 `最优损失 + fit_allowance` 的允许集
  上逐成分极值；区间宽度 ≤ `component_tol` 才报告为可区分。
- **发布资格**：消费波段优先取 `consume_by_record[观测]`，缺项回退全局
  `consume`；逐波段预测区间宽度 ≤ `prediction_atol`，有效消费波段上的加权
  L2 残差 ≤ `residual_tol`；消费波段全灭则该观测无交付资格。配比多解不
  阻止交付——只要预测范围与残差有足够证据，其他合格观测仍可交付。
- **伴随可领取性**：在当前活动面 KKT 零空间与弱活动约束释放方向上，请求
  泛函 `cᵀδx` 必须不变化。配比多解时配比请求被拒（不产生把成分推向端点的
  训练方向），而只依赖可辨识组合的重建请求仍可领取。`wrt` 可选
  `observations` / `basis`，照明、身份与成分约束在微分时固定；消光或零权
  波段的观测扰动伴随恒为 0。

## 运行

```sh
python3 -m pip install -r requirements.txt

# 单元测试（44 个，覆盖建模、QP、分块、拟合、发布、伴随、复测）
python3 -I -m unittest discover -s tests -v

# 独立数值校验：QP 最优性、允许集、伴随有限差分
python3 -I scripts/verify_numerics.py

# 大规模分块画像：全量 40000×512×9 的工作区算术 + 子集实跑
python3 -I scripts/verify_large_scale.py
```

### 复测项目命令行

```sh
# 发起一轮复测（每个 fit 请求产生一条轮次记录）
python3 -I run_unmix.py run inputs/exchange.json \
    --project line-a --round baseline --ledger ledger.json

# 查看当前各轮仍有证据的训练方向与可交付观测
python3 -I run_unmix.py evidence --ledger ledger.json

# 更换照明/底谱后从同一项目复测，再对比两轮判断差异
python3 -I run_unmix.py run new_bundle.json \
    --project line-a --round relight --ledger ledger.json
python3 -I run_unmix.py compare baseline relight --ledger ledger.json
```

每轮记录底谱、照明、逐观测与成分约束的 SHA-256 摘要，因此可查清哪些旧判断
来自当时的观测，并辨认当前哪些训练方向仍有证据。

## 交换包要点

`inputs/exchange.json` 是离线可用的合成包，解析它不需要设备、权重或额外数据。
其中 `dim` 照明把观测 `x2` 的 aqua/blue 倍数置零（消费波段全灭），而 `x1`
在 red/green/ir 上的 mat-a/mat-b 底谱系数相同——正好用于演示“成分不可分辨
但组合重建稳定”的场景。
