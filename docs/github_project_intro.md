# GitHub 项目介绍与开源上传准备清单

## 建议仓库名称
`adpilot-ads-diagnosis-agent`

## GitHub Description（英文 / 中文简介）
- **English**: `AdPilot: A deterministic-analytics + LangGraph Advertising Diagnosis & Auto Research Agent with Mix-Shift decomposition, Hybrid RAG abstention, MDE/Power experiment planner, and 36-case Golden Set eval.`
- **中文**: `AdPilot：面向广告投放分析与自动化研究的 AI Agent 系统（DuckDB + Pandas 确定性指标计算、可解释异常检测、Kitagawa 辛普森悖论拆解、中英双语 Hybrid RAG、LangGraph 双角色编排与 36 条 Golden Set 评测）。`

## 建议 Repository Topics
`advertising-analytics` `ai-agent` `langgraph` `rag` `anomaly-detection` `ab-testing` `fastapi` `streamlit` `duckdb` `pydantic`

## README 核心亮点提炼（供 GitHub 置顶展示）
1. **Strict Separation of Arithmetic & Reasoning**：100% 确定性计算广告 11 项核心 KPI 与 Kitagawa 率-结构分解，杜绝 LLM 数值幻觉。
2. **Epistemic Guard & Insufficient Evidence Gate**：严格区分观测异常与已核实根因，拒绝小样本盲目下结论与虚假 ROI 承诺。
3. **Zero-Key Reproducible Workflow**：无需外部 API Key 即可跑通完整 LangGraph 诊断、Auto Research 样本量计算、Streamlit Demo 与 41 项测试。

## 上传准备状态检查
- 本地 Git 仓库路径：`/home/antigravity/adpilot`
- 敏感文件隔离：`.gitignore` 已忽略 `.env`、`.venv/`、`__pycache__/` 等本地环境与密钥文件；`.env.example` 仅含空占位符。
- 尚未配置远程仓库且未执行 `git push`（遵守不未经授权推送远程的约束）。如需推送到你的 GitHub 仓库，可在本地验证后执行：
  ```bash
  git remote add origin <your-github-repo-url>
  git push -u origin main
  ```
