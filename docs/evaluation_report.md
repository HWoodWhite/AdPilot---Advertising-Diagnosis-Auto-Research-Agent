# AdPilot Golden Set 自动化评测报告

> **数据声明**：All metrics below are measured on AdPilot's 42-case synthetic teaching Golden Set, NOT real ByteDance/TikTok production traffic.

- **评测模式**：`deterministic`
- **Golden Set 样本规模**：`42` 条（覆盖 14 类诊断、文献研究、多智能体审校与边界场景，中英文混合提问）

## 核心评测指标（真实运行实测结果）

| 评测维度 | 实测数值 | 说明 |
|---|---|---|
| Metric Calculation Accuracy | **100.00%** | 对比 Pandas 原始过滤重算真值（含零除 `None` 对齐） |
| Anomaly Detection Precision | **100.00%** | TP=54, FP=0 |
| Anomaly Detection Recall | **100.00%** | TP=54, FN=0 |
| Tool Call Success Rate | **100.00%** | 共执行 `332` 次 Pydantic 强校验工具调用 |
| Structured Output Validity | **100.00%** | 校验 `DiagnosisReport` Schema 且 `verified_root_cause is None` |
| Evidence Coverage | **100.00%** | 诊断/研究案例含 Observed Facts、RAG 引用或拒答说明及免责实验方案 |
| Out-of-KB Abstention Accuracy | **100.00%** | 域外问题及未公开内部参数提问拒答准确率 |
| Literature Citation Rate | **100.00%** | 文献研究案例命中真实可核验 ArXiv 论文比例 |
| Multi-Agent Collab Rate | **100.00%** | Supervisor/Analyst/Researcher/Critic 协作与 Trace 完整率 |
| Critic Approval Rate | **100.00%** | 独立 CriticAgent 审校通过率 |
| Task Completion Rate | **100.00%** | 所有端到端案例综合通过率 |
| Latency (Mean / P50 / P95) | **120.3 / 154.6 / 175.3 ms** | 含 DuckDB 查询、MAD/EWMA/CUSUM、Mix-Shift、RAG/文献检索、Multi-Agent 与 Trace |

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
| `literature_research` | 3 / 3 | 100.0% |
| `multi_agent_critic_and_trace` | 3 / 3 | 100.0% |

## 未通过案例明细
- 无未通过案例（42/42 全量通过）。
