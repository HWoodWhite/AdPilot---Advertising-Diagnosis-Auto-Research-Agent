# AdPilot — Multi-Agent Advertising Diagnosis & Auto Research Agent

> **数据与系统声明**：本项目为面向计算广告投放分析与 Multi-Agent 工程闭环的个人教学/开源演示项目。内置示例数据与评测数据集均为固定随机种子生成的**合成教学数据（Synthetic Teaching Data）**，知识库与文献索引整理自公开计算广告学资料及 ArXiv 公开论文，**不代表且不包含**字节跳动、TikTok Ads 或任何公司的内部广告数据、生产 API、线上架构或算法参数。

---

## 1. 项目背景

在效果广告投放与策略迭代中，算法和运营团队经常需要快速定位并验证复杂问题：
- 为什么某 Campaign 最近 **CTR 异常下降**，而 **CVR 基本稳定**？是素材疲劳、精排 `pCTR` 退化，还是跨国家/设备流量漂移（Mix-Shift / 辛普森悖论）？
- 面对渐进式效果衰退（如连续 10 天每日微跌）、基线包含单日毛刺、或周末周期性波动，如何准确识别真实变点并避免误报？
- 如何将诊断结论与学术文献依据结合，自动规划包含统计功效（Power/MDE）样本量与周期评估的 A/B 验证实验，并用独立 Critic 角色审校防止大模型幻觉？

**AdPilot** 实现了完整的 P0 + P1 + P2 工程闭环：
- **确定性指标与 Kitagawa 拆解引擎**：基于 DuckDB 只读表与 Pandas 计算 11 项广告核心 KPI 及可选漏斗信号，精准分离“切片内速率变化”与“流量结构漂移”。
- **多算法时序异常检测与小样本门禁**：在 Rolling Mean/Std、Z-score、双比例 Z、IQR 基础上，升级 **Robust MAD Modified Z-Score**、**EWMA 控制图**、**Tabular CUSUM 渐进漂移变点检测**与**周内季节性残差校正**，同时坚持 `Insufficient Evidence` 门禁。
- **4-Agent 协作 LangGraph + 有界审校回环**：`SupervisorRouter → AnalystAgent → ResearcherAgent → ExperimentDesignerAgent → CriticAgent`（含 `critic_revision` 有界自修正）。
- **Hybrid RAG + 自动文献调研**：中英双语 BM25 + TF-IDF/SVD（支持切换 Embedding API）RRF 重排与域外拒答；内置 **12 篇 ArXiv 实名核验广告论文索引**，支持实时 ArXiv Atom API 检索与断网回退。
- **可观测性与容器化部署**：集成 **Langfuse Batch Ingestion API** 与本地 JSONL 轨迹落盘，提供 **Docker Compose** 一键编排 FastAPI + Streamlit 双服务。

---

## 2. 系统架构

```mermaid
flowchart TD
    U["User Query / CSV Upload (Streamlit / FastAPI)"] --> S["AdDataStore (DuckDB Read-Only)"]
    U --> R["SupervisorRouter (Bilingual Intent & Scope)"]
    R -->|metric_query| A1["AnalystAgent (Metrics)"]
    R -->|diagnosis / research| A2["AnalystAgent (Metrics + MAD/EWMA/CUSUM + Kitagawa)"]
    R -->|knowledge_qa| RES["ResearcherAgent (Hybrid RAG + ArXiv Literature)"]
    A1 --> RES
    A2 --> RES
    RES -->|needs experiment| EXP["ExperimentDesignerAgent (Power/MDE + Literature Citations)"]
    RES -->|no experiment| CRIT["CriticAgent (4-Axis Audit Scorecard)"]
    EXP --> CRIT
    CRIT -->|rejected & round < 1| REV["CriticRevision (Validate & Repair Guard)"]
    REV --> CRIT
    CRIT -->|approved| OUT["DiagnosisReport + Langfuse / JSONL Trace"]
```

---

## 3. 技术栈

- **核心语言与校验**：Python 3.12+、Pydantic v2、Pydantic Settings
- **分析与异常检测**：Pandas 2.x、NumPy、DuckDB（只读隔离表）、MAD Modified Z / EWMA / CUSUM / Seasonal Residual Z
- **Multi-Agent 与可观测性**：LangGraph (`StateGraph`)、OpenAI-Compatible SDK（DeepSeek / Qwen / OpenAI，无 Key 确定性回退）、Langfuse Batch Ingestion API + JSONL
- **RAG 与文献研究**：`rank-bm25` + `scikit-learn` TF-IDF/SVD + RRF 重排、ArXiv 核验文献索引 + Atom XML 实时接口
- **服务与部署**：FastAPI + Uvicorn、Streamlit + Plotly、Docker & Docker Compose
- **测试与评测**：pytest（54 项自动化测试）、42 条合成 Golden Set 自动评测

---

## 4. 安装与启动指南

### 4.1 本地环境安装

```bash
cd adpilot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
cp .env.example .env
```

> 若暂不填写 `.env` 中的 `LLM_API_KEY`、`EMBEDDING_API_KEY`、`LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`，系统将自动运行在**无 Key 确定性模式**，并自动将轨迹写入 `traces/adpilot_traces.jsonl`。

### 4.2 单命令启动 Streamlit Web Demo（推荐）

```bash
streamlit run app/streamlit_app.py
```

### 4.3 启动独立 FastAPI 后端（可选，提供 Swagger `/docs`）

```bash
uvicorn adpilot.api.app:app --host 127.0.0.1 --port 8000
```

### 4.4 Docker Compose 双服务一键部署（FastAPI + Streamlit）

```bash
docker compose up --build
```

启动后容器内双服务通过健康检查自动联动：UI 默认访问 `http://localhost:8501`，API 文档位于 `http://localhost:8000/docs`。

---

## 5. 示例输入与输出

### 输入示例

- **CSV 数据**：`data/sample_ad_performance.csv`（45 天合成教学数据，含 7 个预设 Campaign）
- **自然语言诊断问题**：
  > `请诊断 CMP_006 为什么整体 CTR 下降？是否发生国家维度 Mix-Shift 辛普森悖论？`

### 实际输出摘要（无 Key 确定性模式实测）

- **Multi-Agent 协作链**：`SupervisorRouter → AnalystAgent → ResearcherAgent → ExperimentDesignerAgent → CriticAgent`
- **Observed Anomaly**：`CTR (-27.7%)`，触发方法：`z_score, iqr, two_proportion_z, mad_modified_z, ewma, cusum, seasonal_z, extreme_pct_shift`，CUSUM 变点日期：`2026-10-09`
- **Kitagawa 率-结构分解 (`country`)**：`total_change = -0.007808`（`rate_effect = +0.001423`, `mix_effect = -0.009231`），判定 `simpsons_paradox_suspected = True`
- **Verified Root Cause**：`None`（`unverified_observational_only`）
- **文献与实验方案**：引用 `arXiv:2208.07766v4`（SRM 校验）等公开论文，自动估算 `MDE=10%, alpha=0.05, power=0.80` 样本量与周期，经 `CriticAgent` 4 维评分（`overall=1.0`）审校通过并生成 `trace_id`。

---

## 6. 测试与 42 条 Golden Set 评测真实结果

运行命令：

```bash
pytest -v
python eval/run_eval.py --mode deterministic
```

以下均为本机真实运行输出结果（数据集：`eval/golden_set.json`，共 42 条合成案例，覆盖 14 类场景）：

- **Pytest 自动化测试**：`54 passed`（0 failed, 0 skipped）
- **Metric Calculation Accuracy**：`100.00%`（对比独立 Pandas 重算真值，含零除 `None` 校验）
- **Anomaly Detection Precision / Recall**：`100.00%` / `100.00%`（`TP=54, FP=0, FN=0`）
- **Tool Call Success Rate**：`100.00%`（共执行 `332` 次 Pydantic 强校验工具调用）
- **Structured Output Validity**：`100.00%`
- **Evidence Coverage**：`100.00%`
- **Out-of-KB Abstention Accuracy**：`100.00%`
- **Literature Citation Rate**：`100.00%`（文献研究案例命中真实可核验 ArXiv 论文）
- **Multi-Agent Collab Rate / Critic Approval Rate**：`100.00%` / `100.00%`
- **Task Completion Rate**：`100.00%`（42/42 全量通过）
- **端到端延迟 (Mean / P50 / P95)**：`161.8 ms` / `190.4 ms` / `265.4 ms`（详见 [docs/evaluation_report.md](docs/evaluation_report.md)）

---

## 7. 已知限制与后续方向

1. 当前内置数据与 Golden Set 为合成教学数据，尚未接入真实脱敏线上竞价流进行百万级 QPS 压测。
2. 本地默认稠密检索采用轻量 TF-IDF+SVD；如需更强语义泛化，可在 `.env` 中填入 `EMBEDDING_API_KEY`。
3. 当前无真实外部 LLM Key 与 Langfuse 云端账号压测环境，LLM 合成、Critic 自修正闭环与 Langfuse Batch HTTP 上报均已通过严格 Mock 单元测试验证，填入对应密钥即可切换真实调用。
