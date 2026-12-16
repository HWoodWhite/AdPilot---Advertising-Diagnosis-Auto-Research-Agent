# 简历优化建议与 AdPilot 项目经历文案 (P0 + P1 + P2 完整版)

> **信息来源声明**：经检查当前工作目录 `/home/antigravity`，未发现本地简历文件。以下简历项目描述与修改建议严格基于你在对话提示词中提供的三段背景经历（华夏银行 RAG + NL2SQL、智游Plan、数据分析经历）以及本次实际开发、测试并评测完成的 **AdPilot** 项目真实成果编写，绝不虚构未读取的简历内容、线上生产数据或未发生的业务收益。

---

## 一、适合一页中文简历的 AdPilot 项目经历（可直接嵌入“项目经历”板块）

**AdPilot — 多智能体广告投放诊断与 Auto Research 系统（个人开源项目 / 合成数据验证）**  
*技术栈：Python, LangGraph, FastAPI, Streamlit, DuckDB, Pandas, Pydantic, Hybrid RAG, Langfuse, Docker Compose, pytest*
- **项目定位与多智能体架构**：针对效果广告异常归因与实验研究流程，基于 LangGraph `StateGraph` 构建 4 角色协作系统（`SupervisorRouter → AnalystAgent → ResearcherAgent → ExperimentDesignerAgent → CriticAgent`），设计有界 1 轮 `critic_revision` 自我修正回环与无 API Key 确定性回退模式（全程采用 45 天合成教学数据，非真实生产流量）。
- **确定性指标引擎与多维归因**：基于 DuckDB 只读表与 Pandas 实现 11 项广告核心 KPI 计算及脏数据清洗；引入 Kitagawa 率-结构精确分解定量识别跨国家/设备流量漂移（Mix-Shift）与辛普森悖论。
- **高级时序异常检测与认知边界**：构建 Rolling/Z-score/双比例 Z/IQR 基线，进一步集成 **Robust MAD Modified Z-Score**（抗单日毛刺）、**EWMA 控制图**、**Tabular CUSUM 渐进漂移变点检测**与**周内季节性残差校正**，配合小样本 `Insufficient Evidence` 门禁，严格隔离 `Observed Anomaly` 与 `Verified Root Cause`。
- **Hybrid RAG、自动文献调研与实验规划**：实现中英双语 BM25 + TF-IDF/SVD（兼容 Embedding API）RRF 融合重排及域外拒答；内置 **12 篇核验 ArXiv 广告论文索引**并支持实时 ArXiv Atom API 检索；集成正态近似双比例 Power/MDE 实验样本量计算器自动生成带护栏与回滚标准的 A/B 方案。
- **可观测性、容器化与自动化评测**：实现 **Langfuse Batch Ingestion API** 与本地 JSONL 轨迹追踪；使用 Docker Compose 编排 FastAPI + Streamlit 双容器健康联动部署；通过 **54 项 pytest 测试**与 **42 条中英双语合成 Golden Set 评测**，在无 Key 模式下实现指标计算准确率 **100%**、异常检测 Precision/Recall **100%**（`TP=54, FP=0, FN=0`）、332 次工具调用成功率 **100%**、文献引用与多智能体审校通过率 **100%**（端到端均值延迟 **161.8 ms**）。

---

## 二、与原有三段经历的简历联动建议

1. **AdPilot** 置于项目经历首位，直接对接字节国际化广告投放 Agent 岗位 JD 的六大核心职责（链路诊断、RAG 知识库、Auto Research 文献与实验设计、Multi-Agent 协作、研发工具链与可观测评测）。
2. **智游Plan** 与 **华夏银行 RAG + NL2SQL** 紧随其后，形成“高可靠 Agent 结构化校验与 Repair 闭环 + Hybrid Retrieval/Rerank + 统计/广告数据分析”的连贯技术主线。
3. **合规红线**：务必保留“个人开源项目 / 合成数据验证”及“合成 Golden Set”标注，严禁包装为生产环境经历或虚构线上 ROI 提升。
