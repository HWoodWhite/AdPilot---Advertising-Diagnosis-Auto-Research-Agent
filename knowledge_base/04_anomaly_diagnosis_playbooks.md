---
doc_id: kb_04_anomaly_playbooks
title: 常见广告异常诊断手册与辛普森悖论排查
source_type: curated_educational_reference
source_note: 基于公开广告投放诊断方法论与统计学因果拆解整理（教学与演示用途）
version: "1.0.0"
topics:
  - CTR下降
  - CVR下降
  - CPA上升
  - ROAS下降
  - 曝光下降
  - 素材疲劳
  - 辛普森悖论
  - Mix-Shift
  - 小样本
---

## 六大核心异常的链路排查矩阵

1. **CTR 异常下降（且 CVR 基本稳定）**：
   - 首要排查 **Creative 素材疲劳 (Creative Fatigue)**：检查 `frequency`（频次）是否显著升高、头部旧创意是否集中下滑。
   - 其次排查 **Traffic Mix-Shift（流量结构漂移）**：通过按国家（Country）、设备（Device）、广告组（Ad Group）做 Kitagawa 率与结构分解，验证是否低 CTR 国家/版位占比突然扩大导致整体均值被拉低。
   - 再次排查 **Ranking / Reranking 变化**：是否发生广告位降权、混排策略变更或 `pCTR` 校准漂移。
2. **CVR 异常下降（且 CTR 基本稳定）**：
   - 首要排查 **Post-Click 落地页与转化漏斗**：观察 `landing_page_views / clicks` 是否同步下降（页面加载超时、404、跳转中断、特定 OS 兼容 Bug）。
   - 其次排查 **Tracking & Attribution 追踪归因异常**：Pixel / SDK 事件漏报、iOS ATT/SKAN 归因窗口延迟或回传开关误改。
   - 再次排查 **Pre-ranking / 流量意图漂移**：是否扩展了泛人群或低质量流量，吸引点击但缺乏购买/安装意愿。
3. **CPA 异常上升 & ROAS 异常下降**：
   - 使用分解公式 `CPA = CPC / CVR` 与 `ROAS = (CVR * AOV) / CPC` 判断主因是 **分母恶化（CVR 下降）** 还是 **分子恶化（CPC / 竞价出清价飙升）**。
   - 若 `CPC` 暴涨且 `Spend` 增加或 `auction_win_rate` 下降，重点核查出价调整与大盘竞价竞争加剧。
4. **Spend 异常增长**：
   - 核查预算上限调整、Pacing 策略放开、竞价成本上升导致的单位点击成本膨胀，或重复归因/异常流量突增。
5. **Impressions 异常下降**：
   - 若 `CTR` 与 `CVR` 稳定而曝光骤降，优先沿 **Recall / Targeting / Bidding Pacing / Reranking** 排查：定向收缩、出价低于大盘底价（`auction_win_rate` 暴跌）、预算提前耗尽、素材审核或频控阈值收紧。

## 辛普森悖论 (Simpson's Paradox) 与样本量门禁原则

- **辛普森悖论识别**：当整体大盘 `CTR` 或 `ROAS` 下降，但拆解到各个子国家或子设备后，每个子切片自身指标却持平甚至微升时，变化完全由高表现切片流量占比萎缩、低表现切片占比上升（Mix-Shift）引起。此时盲目更换表现正常的创意不仅无效，还可能损害核心人群效果。
- **Observed Anomaly vs Verified Root Cause**：观测数据上的统计异常与多维拆解只能提出 `Possible Cause（可能原因）`，**不得**在未检查后端日志、落地页监控或 A/B 对照验证前直接断言“已确认业务根因”。
- **小样本谨慎原则**：当基线天数不足、曝光/点击/转化样本量过低时，统计方差极大，应显式标记 `Insufficient Evidence`，等待更多样本或补充对照核验。
