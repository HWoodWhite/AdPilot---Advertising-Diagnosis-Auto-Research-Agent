# AdPilot 系统架构设计说明

## 1. 设计原则

1. **计算确定性原则**：所有投放指标聚合、环比/基线对比、Kitagawa 率-结构拆解、统计检验（Rolling Mean/Std、Z-score、Two-proportion Z、IQR）及实验样本量（Power/MDE）全部由经过单测验证的 Python/Pandas/DuckDB 代码执行，LLM 不做任何算术计算。
2. **只读数据隔离原则**：`AdDataStore` 在数据入库阶段完成列名检查、类型强制转换、日期解析与异常行隔离（如负值行剔除、`clicks > impressions` 告警），之后仅向 Agent 工具层暴露参数化只读 DuckDB SQL 查询接口，任何 Agent 工具均无法修改原始数据。
3. **认知边界（Epistemic Guard）原则**：观测统计异常（`Observed Anomaly`）不等同于已确认业务根因（`Verified Root Cause`）。系统在结构化输出 Schema 与 `validator.py` 双重层级强制约束 `verified_root_cause = None`，并过滤保证 ROI 提升的越界结论。
4. **双模式同图执行原则**：LangGraph `StateGraph` 在“无 API Key 确定性模式”和“有 API Key LLM 增强模式”下走完全相同的工具调度图与验证闭环，保证离线零依赖可复现。

## 2. 核心模块分层

| 层级 | 目录/文件 | 核心职责 |
|---|---|---|
| Schema 契约层 | `src/adpilot/schemas/*.py` | 定义指标、异常、RAG 引用、工具输入输出及报告的严格 Pydantic 模型 |
| 只读数据层 | `src/adpilot/data/store.py` | CSV 校验清洗、异常隔离、内存 DuckDB 注册与参数化只读查询 |
| 分析引擎 (Module A) | `src/adpilot/analytics/engine.py`, `breakdown.py` | 11 项广告 KPI 计算（零除返回 `None`）、6 维聚合、Kitagawa Mix-Shift 拆解 |
| 异常检测 (Module B) | `src/adpilot/anomaly/detector.py` | 6 类广告指标异常规则、小样本 `Insufficient Evidence` 门禁、漏斗环节假设映射 |
| 知识库与 RAG (Module C) | `knowledge_base/*.md`, `src/adpilot/rag/*` | 中英双语分词、BM25 + TF-IDF/SVD（或 API Embedding）混合检索、RRF + Rerank 与域外拒答 |
| 自动研究 (Module E) | `src/adpilot/research/power.py`, `planner.py` | 正态近似双比例样本量与实验天数计算、可执行 A/B 实验计划生成 |
| 受控工具层 | `src/adpilot/tools/registry.py` | 6 个受控工具的 Pydantic 入参/出参校验与延迟追踪 (`ToolTraceEntry`) |
| 双角色图编排 (Module D) | `src/adpilot/agent/graph.py`, `intent.py`, `validator.py` | LangGraph `StateGraph` 串接 Diagnosis Role 与 Auto Research Role 及 Validate/Repair |
| 服务与演示层 | `src/adpilot/api/app.py`, `app/streamlit_app.py` | FastAPI REST 接口与 Streamlit 交互式诊断台 + Markdown 报告导出 |

## 3. LangGraph 双角色状态流转

1. **`intent_analysis`**：识别提问语言（`zh`/`en`）、Campaign、国家/设备切片、日期区间与意图类型（`diagnosis` / `metric_query` / `knowledge_qa` / `research_request`）。
2. **`metric_query`**：调用 `query_campaign_metrics`，得到严格聚合后的基础指标与可选诊断特征（`frequency`, `lp_view_rate`, `avg_bid`, `auction_win_rate`）。
3. **`anomaly_detection`**：调用 `detect_anomalies` 与 `compare_periods`，产出基线统计量与 `ObservedAnomaly` / `Insufficient Evidence`。
4. **`dimension_breakdown`**：沿 `country`、`device`、`creative_id`、`ad_group_id` 执行 Kitagawa 拆解，识别是否存在 Mix-Shift 与辛普森悖论。
5. **`knowledge_retrieval`**：结合用户问题与观测异常信号检索广告知识库并附带版本化来源引用（或触发域外拒答）。
6. **`diagnosis_synthesis`**：整合事实、候选假设与待核验项；若配置 `LLM_API_KEY`，调用 OpenAI-Compatible 模型进行结构化综合并在 JSON 失败时自动重试修复。
7. **`auto_research`**（Auto Research Agent 角色）：当检测到异常或用户请求实验规划时，调用 `generate_experiment_plan` 输出含确定性样本量估计的实验方案。
8. **`evidence_validation`**：统一执行 Pydantic 校验、数值一致性核验、`verified_root_cause=None` 强制锁定与非保证免责检查，生成最终 `DiagnosisReport`。
