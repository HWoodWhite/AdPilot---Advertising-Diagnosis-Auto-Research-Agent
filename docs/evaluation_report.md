# AdPilot Golden Set 自动化评测报告

> **数据声明**：All metrics below are measured on AdPilot's 36-case synthetic teaching Golden Set, NOT real ByteDance/TikTok production traffic.

- **评测模式**：`deterministic`
- **Golden Set 样本规模**：`36` 条（覆盖 12 类诊断与边界场景，中英文混合提问）

## 核心评测指标（真实运行实测结果）

| 评测维度 | 实测数值 | 说明 |
|---|---|---|
| Metric Calculation Accuracy | **100.00%** | 对比 Pandas 原始过滤重算真值（含零除 `None` 对齐） |
| Anomaly Detection Precision | **100.00%** | TP=45, FP=0 |
| Anomaly Detection Recall | **100.00%** | TP=45, FN=0 |
| Tool Call Success Rate | **100.00%** | 共执行 `250` 次 Pydantic 强校验工具调用 |
| Structured Output Validity | **100.00%** | 校验 `DiagnosisReport` Schema 且 `verified_root_cause is None` |
| Evidence Coverage | **100.00%** | 诊断/研究案例含 Observed Facts、RAG 引用或拒答说明及免责实验方案 |
| Out-of-KB Abstention Accuracy | **100.00%** | 域外问题及未公开内部参数提问拒答准确率 |
| Task Completion Rate | **100.00%** | 所有端到端案例综合通过率 |
| Latency (Mean / P50 / P95) | **101.1 / 129.9 / 153.4 ms** | 含 DuckDB 查询、统计检验、Mix-Shift 分解、RAG 与图编排 |

## 分场景通过率明细

| 场景类别 (Category) | 通过数 / 总数 | 通过率 |
|---|---|---|
| `normal_performance` | 3 / 3 | 100.0% |
| `ctr_drop` | 3 / 3 | 100.0% |
| `cvr_drop` | 3 / 3 | 100.0% |
| `cpa_spike` | 3 / 3 | 100.0% |
| `roas_drop` | 3 / 3 | 100.0% |
| `multi_metric_anomaly` | 3 / 3 | 100.0% |
| `missing_data` | 3 / 3 | 100.0% |
| `zero_denominator` | 3 / 3 | 100.0% |
| `small_sample` | 3 / 3 | 100.0% |
| `mixed_dimension_shift` | 3 / 3 | 100.0% |
| `uncertain_root_cause` | 3 / 3 | 100.0% |
| `out_of_kb_abstention` | 3 / 3 | 100.0% |

## 未通过案例明细
- 无未通过案例（36/36 全量通过）。
