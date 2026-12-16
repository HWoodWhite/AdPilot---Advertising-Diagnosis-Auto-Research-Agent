# AdPilot 系统架构设计说明 (P0 + P1 + P2)

## 1. 核心设计原则

1. **计算确定性原则**：所有投放指标聚合、环比对比、Kitagawa 率-结构拆解、统计与时序异常检测（Rolling Mean/Std、Z-score、Two-proportion Z、IQR、MAD Modified Z、EWMA、CUSUM、Seasonal Residual Z）及 A/B 样本量（Power/MDE）均由 Python/Pandas/DuckDB 确定性代码完成，严禁 LLM 参与算术运算。
2. **只读数据隔离原则**：`AdDataStore` 在入库时完成 Schema 校验、类型强转与异常行隔离，仅向工具层暴露参数化只读 DuckDB SQL 查询接口。
3. **认知边界与独立审校原则**：观测异常（`Observed Anomaly`）不能直接作为已核实根因（`Verified Root Cause`）。系统在 `CriticAgent` 与 `validator.py` 双重层级强制约束 `verified_root_cause = None`，并在检测到未接地百分比或保证 ROI 越界措辞时自动触发有界 `critic_revision` 修复。
4. **双模式同图执行原则**：无外部 Key 时运行完整 Multi-Agent 图、离线 Hybrid RAG、离线 verified ArXiv 文献索引与本地 JSONL 轨迹落盘；填入对应 Key 后无缝接入 OpenAI-Compatible LLM、Embedding API、Live ArXiv 与 Langfuse 远程监控。

## 2. 核心模块分层

| 层级 | 目录/文件 | 核心职责 |
|---|---|---|
| Schema 契约层 | `src/adpilot/schemas/*.py` | 定义指标、高级异常信号、RAG/ArXiv 文献、智能体消息、Critic 评分、Span 及报告模型 |
| 只读数据层 | `src/adpilot/data/store.py` | CSV 校验清洗、异常隔离、内存 DuckDB 注册与参数化只读查询 |
| 分析引擎 (Module A) | `src/adpilot/analytics/engine.py`, `breakdown.py` | 11 项广告 KPI 计算（零除返回 `None`）、6 维聚合、Kitagawa Mix-Shift 拆解 |
| 高级异常检测 (Module B+P2) | `src/adpilot/anomaly/detector.py`, `advanced.py` | 6 类指标异常、小样本门禁、Robust MAD/IQR Z-score、EWMA、CUSUM 变点检测与周内季节性残差校正 |
| RAG 与自动文献调研 (Module C+P2) | `knowledge_base/*.md`, `literature_catalog.json`, `src/adpilot/rag/*`, `src/adpilot/research/literature.py` | 中英双语 Hybrid RAG（BM25+SVD/API+RRF+Rerank）、12 篇 ArXiv 核验文献索引 + 实时 ArXiv API 检索与域外拒答 |
| 实验规划 (Module E) | `src/adpilot/research/power.py`, `planner.py` | 正态近似双比例样本量与实验天数计算、可执行 A/B 实验计划生成 |
| 受控工具层 | `src/adpilot/tools/registry.py` | 7 个受控只读工具的 Pydantic 入参/出参校验与延迟追踪 |
| Multi-Agent 图编排 (Module D+P2) | `src/adpilot/agents/*.py`, `src/adpilot/agent/graph.py`, `validator.py` | LangGraph 串联 `SupervisorRouter`、`AnalystAgent`、`ResearcherAgent`、`ExperimentDesignerAgent` 与 `CriticAgent`（含 1 轮有界修订） |
| 可观测性 (P2) | `src/adpilot/observability/tracer.py` | 分层 Span/Score 收集、本地 JSONL 轨迹落盘及 Langfuse Batch Ingestion API 上报 |
| 服务、界面与容器化 | `src/adpilot/api/app.py`, `app/streamlit_app.py`, `Dockerfile`, `docker-compose.yml` | FastAPI REST 服务、4-Tab Streamlit 交互台与健康检查双容器编排 |
