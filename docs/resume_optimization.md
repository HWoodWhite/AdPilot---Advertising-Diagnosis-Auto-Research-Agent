# 简历优化建议与 AdPilot 项目经历文案

> **信息来源声明**：经检查当前工作目录 `/home/antigravity`，未发现本地简历文件。以下简历项目描述与修改建议严格基于你在对话提示词中提供的三段背景经历（华夏银行 RAG + NL2SQL、智游Plan、数据分析经历）以及本次实际开发、测试并评测完成的 **AdPilot** 项目真实成果编写，绝不虚构未读取的简历内容、线上生产数据或未发生的业务收益。

---

## 一、适合一页中文简历的 AdPilot 项目经历（可直接嵌入“项目经历”板块）

**AdPilot — 广告投放诊断与 Auto Research Agent 系统（个人开源项目 / 合成数据验证）**  
*技术栈：Python, LangGraph, FastAPI, Streamlit, DuckDB, Pandas, Pydantic, Hybrid RAG, pytest*
- **项目背景与定位**：针对效果广告异常定位与实验规划场景，独立设计并实现集广告指标分析、异常归因、领域 RAG 检索、实验方案生成与评测闭环于一体的 AI Agent 系统（采用自建 45 天合成教学数据集，明确标注非真实生产流量）。
- **确定性指标引擎与维度拆解**：基于 DuckDB 只读表与 Pandas 实现 11 项广告核心 KPI（CTR/CVR/CPC/CPM/CPA/ROAS 等）计算与空值/零除/异常行清洗；引入 Kitagawa 率-结构精确分解检测跨国家/设备流量漂移（Mix-Shift）与辛普森悖论。
- **可解释异常检测与认知边界约束**：构建基于 Rolling Mean/Std、Z-score、双比例检验与 IQR 的 6 类指标异常基线及小样本 `Insufficient Evidence` 门禁；严格分离 `Observed Anomaly` 与 `Verified Root Cause`，并映射至召回、粗排、精排、混排、出价与落地页环节。
- **中英双语 Hybrid RAG 与双角色 LangGraph 编排**：基于公开广告原理文档构建知识库，实现中英双语 BM25 + TF-IDF/SVD（兼容 Embedding API）RRF 融合重排及域外/内部参数问题拒答；使用 LangGraph `StateGraph` 串联 Diagnosis 与 Auto Research 角色，集成双比例统计功效（Power/MDE）实验样本量计算器及无 Key 确定性回退与 Validate/Repair 校验环。
- **工程交付与自动化评测**：封装 FastAPI REST 服务与 Streamlit 交互工作台；编写 **43 项 pytest 测试**（100% 通过）与 **36 条中英双语合成 Golden Set 评测**，在无 Key 确定性模式下实现指标计算准确率 **100%**、异常检测 Precision/Recall **100%**、250 次 Pydantic 工具调用成功率 **100%**、域外拒答率 **100%**（端到端均值延迟 **101.09 ms**）。

---

## 二、与原有三段经历的简历联动与排布建议

1. **突出“工程可信度 + 广告垂直迁移力”**：
   - 将 **AdPilot** 放在项目经历首位，直接补齐 HR 关注的“广告业务理解（漏斗/竞价/A/B 实验/归因）、异常诊断链路与 Agent 评测体系”短板。
   - 第二项放 **智游Plan**（强调 `FastAPI + Pydantic + Generate/Interpret/Repair + 400+ 测试` 的高可靠 Agent 工程习惯如何在 AdPilot 的数值校验与 Repair 闭环中得到延续）。
   - 第三项放 **华夏银行 RAG + NL2SQL**（强调 Hybrid Retrieval + Rerank + 工具调用的检索工程能力在 AdPilot 中英双语广告知识库中的迁移复用）。
   - 实习/分析经历保留 **电商用户数据分析**（Pandas/SQL/统计学基础与本次 Kitagawa 分解、MDE 样本量计算形成统计能力呼应）。
2. **合规与诚实红线自查**：
   - 必须保留“个人开源项目 / 合成数据验证”及“合成 Golden Set”字样，切勿将 AdPilot 包装为任何广告公司的生产系统或实习经历。
   - 不得写“提升投放 ROI X%”或“已上线字节广告平台”等虚假结果；所有数字仅引用真实跑出的 `43 项 pytest`、`36 条 Golden Set` 与实测延迟/准确率。
