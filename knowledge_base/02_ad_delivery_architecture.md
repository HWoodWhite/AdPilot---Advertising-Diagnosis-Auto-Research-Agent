---
doc_id: kb_02_delivery_architecture
title: 现代广告投放系统全链路架构：召回、粗排、精排与混排
source_type: curated_educational_reference
source_note: 基于公开计算广告与推荐系统通用多阶段漏斗架构整理（非特定厂商内部架构）
version: "1.0.0"
topics:
  - 召回
  - 粗排
  - 精排
  - 混排
  - eCPM
  - Recall
  - Pre-ranking
  - Ranking
  - Reranking
---

## 多阶段漏斗概览 (Multi-Stage Ad Funnel)

现代在线广告系统在数十毫秒内从百万级候选广告中选出最合适的广告，通常采用多阶段漏斗架构以平衡计算延迟与排序精度：

1. **召回层 (Recall / Retrieval)**：通过定向条件索引（地域、设备、OS、人群包）以及向量双塔召回、行为协同召回等方式，从海量广告库中筛选数千条合法且具有基础相关性的候选广告。常见异常表现：定向收窄、预算耗尽、审核拒登或索引过滤过严会导致曝光量（Impressions）断崖式下跌，但留存流量的 `CTR`/`CVR` 可能保持稳定甚至略升。
2. **粗排层 (Pre-ranking)**：使用轻量级双塔/浅层神经网络对数千候选快速打分并截断至数百条，为精排降低算力开销。若粗排特征滞后或阈值截断异常，可能导致高潜力新创意被提前过滤（冷启动困难）或引入低质流量。
3. **精排层 (Ranking)**：核心预估模型精准预测 `pCTR`（点击率预估）与 `pCVR`（转化率预估），并结合出价计算核心排序指标 **eCPM**。
4. **混排与重排层 (Reranking / Mixing)**：综合考虑广告多样性（创意打散、同广告主频控）、广告与自然内容混排比例（Ad Load）、生态体验惩罚及商业化全局目标，决定最终下发的广告位置与频次。

## eCPM 竞价排序公式与模型校准 (Calibration)

在经典效果广告竞价框架中，广告在竞价中的期望千次展示价值通常表示为：
- `eCPM = 1000 * Bid_effective * pCTR`（CPC 模式）或 `eCPM = 1000 * Bid_cpa * pCTR * pCVR`（oCPA/oCPM 模式），并辅以质量分与负反馈惩罚项。
- **校准偏差 (Miscalibration)**：当精排模型的预测均值（如平均 `pCTR` 或 `pCVR`）系统性偏离真实后验值（`Actual CTR / CVR`）时：
  - 若 `pCTR` 过高估计，广告会赢得更多原本匹配度较差的竞价，导致实际 `CTR` 下降或空耗；
  - 若 `pCVR` 过高估计，广告主实际 `CPA` 会高于目标 `Target CPA` 造成超成本；
  - 若 `pCTR` 或 `pCVR` 显著低估，广告竞价竞争力下降，直接引发 `auction_win_rate` 与 `Impressions` 下滑。
