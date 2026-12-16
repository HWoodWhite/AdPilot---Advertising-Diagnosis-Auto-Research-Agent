# AdPilot Demo 运行与操作指南

## 1. 一键启动 Streamlit Demo（无需 API Key）

```bash
cd /home/antigravity/adpilot
source .venv/bin/activate
streamlit run app/streamlit_app.py
```

启动后在浏览器访问控制台展示的本地地址（默认 `http://localhost:8501`）。

## 2. 推荐演示脚本（5 分钟完整展示）

1. **数据集选择与数据质量校验**：
   - 在左侧边栏选择内置“合成示例数据 (45天, 7个Campaign)”，体验 7 类典型广告场景。
   - 切换至“边界异常数据 (Edge Cases)”，展开顶部“数据质量告警”，展示系统对负值行剔除、`clicks > impressions` 警告、`NaN` 填充与分母为 0 返回 `N/A` 的鲁棒性。
2. **指标概览与多维趋势分析（Tab 1）**：
   - 选择 `CMP_002 (Global_Creative_Fatigue)`：观察最后 7 天 `CTR` 明显下滑而 `CVR` 平稳，在多维拆解区切换 `creative_id` 可见 `CR_002_A` 为主要拖累源。
   - 选择 `CMP_006 (APAC_MixShift_Simpson)`：在多维拆解区选择维度 `country` 与指标 `ctr`，界面自动弹出**辛普森悖论 / Mix-Shift 警示**（`US` 与 `ID` 各自 CTR 均微升，但整体 CTR 被 `ID` 流量占比上升拉低）。
   - 选择 `CMP_007 (BR_NewLaunch_LowSample)`：所有 6 项异常规则均安全标记为 `insufficient_evidence`，避免小样本误判。
3. **Diagnosis & Auto Research Agent 对话（Tab 2）**：
   - 点击预设问题按钮或自由输入中文/英文诊断问题，查看：
     - 核心结论摘要与 `Verified Root Cause: None` 认知边界提示
     - `Observed Facts` vs `Needs Verification`
     - 按广告漏斗环节排序的候选假设
     - Auto Research 实验建议（含确定性计算的 `Sample / Arm` 与 `Estimated Days`）
     - 展开 **Agent 工具调用链路 Trace** 查看每次 Pydantic 校验的工具入参与耗时
     - 点击 **导出 Markdown 诊断报告** 下载完整分析文档
4. **知识库 Hybrid RAG 检索与域外拒答（Tab 3）**：
   - 输入广告领域问题（如“召回、粗排、精排、混排有什么区别？”）查看文档章节引用与 BM25/Dense 分数。
   - 输入域外或内部参数问题（如“字节跳动内部生产环境的精排超参数权重是多少？”）验证系统的诚实拒答行为。

## 3. 独立 FastAPI 服务联调

```bash
uvicorn adpilot.api.app:app --host 127.0.0.1 --port 8000
```

- Swagger 交互文档：`http://127.0.0.1:8000/docs`
- 在 Streamlit 左侧边栏“调用链路”中选择 **“连接独立 FastAPI 服务”**，即可通过 HTTP REST API 驱动全部诊断与 CSV 上传流程。
