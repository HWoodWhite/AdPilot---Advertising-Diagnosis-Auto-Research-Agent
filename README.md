# AdPilot — Advertising Diagnosis & Auto Research Agent

> **数据与系统声明**：本项目为面向计算广告投放分析与 Agent 工程闭环的个人教学/开源演示项目。内置示例数据与评测数据集均为固定随机种子生成的**合成教学数据（Synthetic Teaching Data）**，知识库整理自公开计算广告学与统计实验资料，**不代表且不包含**字节跳动、TikTok Ads 或任何公司的内部广告数据、生产 API、线上架构或算法参数。

---

## 1. 项目背景

在效果广告投放分析中，运营与算法团队经常需要回答一类高度复合的问题：
- 为什么某 Campaign 最近 **CTR 异常下降**，而 **CVR 基本稳定**？是素材疲劳还是跨国家/设备流量漂移（Mix-Shift / 辛普森悖论）？
- 为什么 **CPA 飙升且 ROAS 滑坡**？瓶颈在竞价成本（CPC/CPM）、落地页转化漏斗还是追踪归因？
- 当仅有几天曝光或极少转化时，指标波动能否直接下结论？如果能验证假设，至少需要多少样本量与实验周期（MDE / Power）？

**AdPilot** 将 **确定性指标计算引擎（DuckDB + Pandas）**、**可解释统计异常检测**、**中英双语 Hybrid RAG 知识库** 与 **LangGraph 受控双角色工作流（Diagnosis Agent + Auto Research Agent）** 结合在一起，实现“数据读取 → 指标计算 → 异常定位 → 维度归因 → 知识检索 → 证据校验 → 实验规划 → 自动化评测”的完整工程闭环，并原生支持 **无 API Key 确定性可运行模式** 与 **OpenAI-Compatible LLM 增强 + Validate/Repair 闭环模式**。

---

## 2. 系统架构

```mermaid
flowchart TD
    U["User Query / CSV Upload (Streamlit / FastAPI)"] --> S["AdDataStore (DuckDB Read-Only)"]
    U --> G["LangGraph StateGraph (AdPilotAgent)"]
    subgraph Diagnosis["Role 1: Diagnosis Agent"]
        N1["intent_analysis (Bilingual Parser)"] --> N2["metric_query (AnalyticsEngine)"]
        N1 --> N5["knowledge_retrieval (Hybrid RAG)"]
        N2 --> N3["anomaly_detection (Rolling/Z-score/IQR)"]
        N3 --> N4["dimension_breakdown (Kitagawa Mix-Shift)"]
        N4 --> N5
        N5 --> N6["diagnosis_synthesis (Deterministic or LLM)"]
    end
    subgraph Research["Role 2: Auto Research Agent"]
        N6 --> N7["auto_research (Power/MDE + ExperimentPlan)"]
    end
    N6 --> N8["evidence_validation (Epistemic & Numeric Guard)"]
    N7 --> N8
    N8 --> R["DiagnosisReport + Markdown Export"]
```

---

## 3. 技术栈

- **核心语言与校验**：Python 3.12+、Pydantic v2、Pydantic Settings
- **分析与存储层**：Pandas 2.x、NumPy、DuckDB（只读隔离分析表）
- **Agent 编排与 LLM**：LangGraph (`StateGraph`)、OpenAI-Compatible SDK（支持 DeepSeek / Qwen / OpenAI，含无 Key 确定性回退与 Validate/Repair 校验环）
- **Hybrid RAG**：`rank-bm25` 词法检索 + `scikit-learn` TF-IDF/SVD 稠密向量（支持配置切换 `EMBEDDING_API_KEY`）+ RRF 融合 + 轻量 Rerank + 域外拒答门禁
- **服务与界面**：FastAPI + Uvicorn（REST API）、Streamlit + Plotly（交互式 Demo）
- **测试与评测**：pytest（43 项自动化测试）、36 条合成 Golden Set 自动评测

---

## 4. 安装与启动指南

### 4.1 本地环境安装

```bash
cd /home/antigravity/adpilot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
cp .env.example .env
```

> 若暂不填写 `.env` 中的 `LLM_API_KEY` 与 `EMBEDDING_API_KEY`，系统将自动运行在**无 Key 确定性模式**下，所有核心功能、Streamlit Demo、FastAPI 服务与评测均可完整执行。

### 4.2 单命令启动 Streamlit Web Demo（推荐）

```bash
streamlit run app/streamlit_app.py
```

### 4.3 启动独立 FastAPI 后端（可选，提供 Swagger `/docs`）

```bash
uvicorn adpilot.api.app:app --host 127.0.0.1 --port 8000
```

在 Streamlit 侧边栏切换“连接独立 FastAPI 服务”即可通过 HTTP 联动调试。

### 4.4 Docker 运行（可选）

```bash
docker build -t adpilot:latest .
docker run --rm -p 8501:8501 adpilot:latest
```

---

## 5. 示例输入与输出

### 输入示例

- **CSV 数据**：`data/sample_ad_performance.csv`（45 天合成教学数据，含 7 个预设 Campaign，覆盖健康基线、素材疲劳 CTR 下降、落地页 CVR 下降、竞价 CPC/CPA 飙升、召回曝光下跌、国家 Mix-Shift 辛普森悖论、小样本冷启动）
- **自然语言诊断问题**：
  > `请诊断 CMP_006 为什么整体 CTR 下降？是否发生国家维度 Mix-Shift 辛普森悖论？`

### 实际输出摘要（无 Key 确定性模式实测）

- **Intent / Mode**: `diagnosis` / `deterministic`
- **Observed Anomaly**: `CTR (-27.7%)`（`2026-09-09~2026-10-08` vs `2026-10-09~2026-10-15`）
- **Kitagawa 率-结构分解 (`country`)**:
  - `total_change = -0.007808`
  - `rate_effect = +0.001423`（各国家子切片自身 CTR 实际微升）
  - `mix_effect = -0.009231`（高 CTR 国家 `US` 占比萎缩、低 CTR 国家 `ID` 占比上升）
  - 判定：`mix_shift_detected = True`, `simpsons_paradox_suspected = True`
- **Verified Root Cause**: `None`（`unverified_observational_only`）
- **Auto Research 实验建议**：生成《基于 country 分层流量配额与出价隔离验证实验》，自动计算 `MDE=10%, alpha=0.05, power=0.80` 所需每组样本量与预期实验天数，并附明确非收益保证免责声明。

---

## 6. 关键设计决策

1. **数值计算与 LLM 绝对隔离**：所有 11 项核心指标（`Impressions`, `Clicks`, `Conversions`, `Spend`, `Revenue`, `CTR`, `CVR`, `CPC`, `CPM`, `CPA`, `ROAS`）及可选诊断指标均由 `AnalyticsEngine` 基于 DuckDB + Pandas 确定性代码计算，分母为 0 安全返回 `None`，严禁 LLM 参与算术运算。
2. **Epistemic Guard（观测异常 vs 已证实根因分离）**：`AnomalyDetector` 与 `validator.py` 强制锁定 `verified_root_cause = None`，禁止将相关性波动直接写成“已确认业务根因”，并自动清洗“一定能提升 ROI”等越界表述。
3. **Insufficient Evidence 小样本门禁**：在统计检验之前校验基线天数、当前天数及最小曝光/点击/转化/消耗样本量，不足时直接返回 `Insufficient Evidence`，避免小样本误报。
4. **Kitagawa 精确拆解检测辛普森悖论**：严格满足 `rate_effect + mix_effect == total_change`，精准区分“素材/模型自身恶化”与“流量结构漂移”。
5. **中英双语 Hybrid RAG 与拒答机制**：使用中英文 bigram + 词法 BM25 与 TF-IDF/SVD 稠密向量做 RRF 融合与重排，对域外问题及公司内部私有参数询问主动触发拒答。

---

## 7. 测试与 Golden Set 评测真实结果

运行命令：

```bash
pytest -v
python eval/run_eval.py --mode deterministic
```

以下均为本机真实运行输出结果（数据集：`eval/golden_set.json`，共 36 条合成案例，覆盖 12 类场景）：

- **Pytest 自动化测试**：`43 passed in 14.09s`（0 failed, 0 skipped）
- **Metric Calculation Accuracy**：`100.00%`（对比独立 Pandas 重算真值，含零除 `None` 校验）
- **Anomaly Detection Precision / Recall**：`100.00%` / `100.00%`（`TP=45, FP=0, FN=0`）
- **Tool Call Success Rate**：`100.00%`（共执行 `250` 次 Pydantic 强校验工具调用）
- **Structured Output Validity**：`100.00%`
- **Evidence Coverage**：`100.00%`
- **Out-of-KB Abstention Accuracy**：`100.00%`（3/3 域外及内部参数问题正确拒答）
- **Task Completion Rate**：`100.00%`（36/36 全量通过）
- **端到端平均延迟 (Mean / P50 / P95)**：`101.09 ms` / `129.89 ms` / `153.40 ms`（无 Key 确定性模式）

详见 [docs/evaluation_report.md](docs/evaluation_report.md)。

---

## 8. 已知限制与后续改进方向

### 已知限制
1. 当前内置数据与 Golden Set 为合成教学数据，尚未在真实大规模线上竞价日志上验证吞吐与分布漂移。
2. 本地默认稠密检索采用轻量 TF-IDF+SVD（无需下载大模型权重），在同义词改写场景下语义泛化能力弱于商业 Embedding 模型（配置 `EMBEDDING_API_KEY` 可切换）。
3. 本机环境尚未配置真实线上 LLM API Key 进行在线端到端压测（有 Key 路径与 Repair 逻辑目前通过 Mock 单元测试验证）。

### 后续改进方向 (P2 Roadmap)
- 接入真实公开广告归因数据集（如 Criteo Attribution 公开学术数据集）做跨分布验证。
- 引入 Langfuse / OpenTelemetry 链路可观测性与真实 LLM-as-a-Judge 对比评测。
- 为异常检测补充时间序列变点检测（CUSUM / BOCPD）与多维自动下钻剪枝。
