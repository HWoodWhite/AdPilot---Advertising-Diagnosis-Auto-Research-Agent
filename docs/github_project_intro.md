# GitHub 项目介绍与开源上传准备清单

## 仓库名称
`AdPilot---Advertising-Diagnosis-Auto-Research-Agent`

## GitHub Description（英文 / 中文简介）
- **English**: `AdPilot: Multi-Agent Advertising Diagnosis & Auto Research System (LangGraph 4-Agent + Critic Revision, MAD/EWMA/CUSUM Anomaly Detection, Kitagawa Mix-Shift, Hybrid RAG + Verified ArXiv Literature, Langfuse Tracing, Docker Compose & 42-case Golden Set Eval).`
- **中文**: `AdPilot：面向广告投放诊断与自动化研究的 Multi-Agent 系统（DuckDB/Pandas 确定性指标引擎、MAD/EWMA/CUSUM/季节性异常检测、Kitagawa 辛普森悖论拆解、中英双语 Hybrid RAG、ArXiv 自动文献调研、4-Agent+Critic LangGraph 编排、Langfuse 链路追踪、Docker Compose 部署与 42 条 Golden Set 评测）。`

## 建议 Repository Topics
`advertising-analytics` `multi-agent` `langgraph` `rag` `anomaly-detection` `ab-testing` `langfuse` `fastapi` `streamlit` `duckdb` `docker-compose`

## 核心技术亮点（README / 面试置顶）
1. **Strict Separation of Arithmetic & Reasoning**：100% 确定性计算 11 项广告 KPI、Kitagawa 率-结构拆解与双比例 Power/MDE 样本量，杜绝 LLM 数值幻觉。
2. **Advanced Time-Series Anomaly + Epistemic Guard**：结合 MAD Modified Z、EWMA、CUSUM 变点检测与周内季节性校正，配合小样本 `Insufficient Evidence` 门禁与 `verified_root_cause=None` 约束。
3. **4-Agent Collaboration + Bounded Critic Revision**：`AnalystAgent`、`ResearcherAgent`、`ExperimentDesignerAgent` 与 `CriticAgent` 分工协同，支持自动 ArXiv 文献引证与有界自修正。
4. **Full Observability & Containerized Reproducibility**：支持 Langfuse Batch Ingestion + 本地 JSONL 轨迹记录，提供 `docker compose up --build` 双容器健康联动部署。
