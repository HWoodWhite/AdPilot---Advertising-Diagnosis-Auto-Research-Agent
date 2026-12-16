# AdPilot Demo 运行与操作指南

## 1. 一键启动方式

### 方式 A：本地 Python 环境直接启动 Streamlit
```bash
cd adpilot
source .venv/bin/activate
streamlit run app/streamlit_app.py
```

### 方式 B：Docker Compose 双服务一键编排（FastAPI + Streamlit）
```bash
docker compose up --build
```
- Streamlit UI：`http://localhost:8501`
- FastAPI Swagger 文档：`http://localhost:8000/docs`

## 2. 完整功能演示步骤

1. **数据集选择与数据质量校验**：
   - 在左侧边栏选择内置“合成示例数据 (45天, 7个Campaign)”，或切换“边界异常数据 (Edge Cases)”展示负值行剔除、`clicks > impressions` 告警及零除 `N/A` 保护。
   - 可在左侧边栏第 3 区勾选“启用实时 ArXiv 文献增量检索”（默认关闭以保持离线确定性）。
2. **趋势图与高级异常检测（Tab 1）**：
   - 查看 `CTR / CVR` 与 `Spend / CPA` 交互式趋势图。
   - 异常表同时展示经典 `Z-Score`、`IQR Breach` 以及 P2 的 `MAD Z`、`EWMA`、`CUSUM CP`（变点起始日期）、`Seasonal Z` 与 `Triggered Methods`。
   - 切换 `CMP_006` 并在下方多维拆解选择 `country + ctr`，查看辛普森悖论 / Mix-Shift 警示。
3. **Multi-Agent 诊断与文献研究（Tab 2）**：
   - 点击快捷示例或输入中英文问题，触发 `SupervisorRouter → AnalystAgent → ResearcherAgent → ExperimentDesignerAgent → CriticAgent` 协作流程。
   - 展开 **CriticAgent 独立审校评分卡** 查看 4 维打分（`epistemic_integrity`, `numeric_grounding`, `evidence_coverage`, `experiment_rigor`）。
   - 查看 **自动文献调研参考 (ArXiv Literature Citations)** 与可点击 ArXiv 链接、**Multi-Agent 协作消息流**、**工具调用链路 Trace**，并一键导出完整 Markdown 报告。
4. **广告知识库与文献检索（Tab 3）**：
   - 左侧调试 Hybrid RAG 知识库与域外拒答；右侧调试自动文献检索。
5. **可观测性与链路追踪（Tab 4）**：
   - 查看 Langfuse 连接状态或本地 `traces/adpilot_traces.jsonl` 轨迹明细与各 Agent 节点耗时分布。
