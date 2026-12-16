---
doc_id: kb_01_metrics_funnel
title: 广告核心指标与投放漏斗基础 (Ad Core Metrics & Funnel Basics)
source_type: curated_educational_reference
source_note: 基于公开计算广告学与效果营销标准定义整理（教学与演示用途）
version: "1.0.0"
topics:
  - CTR
  - CVR
  - CPC
  - CPM
  - CPA
  - ROAS
  - 广告指标公式
---

## 核心投放指标定义与数学关系

在效果广告与品牌竞价投放中，基础观测指标（Impressions、Clicks、Conversions、Spend、Revenue）构成漏斗的原始计数，所有效率类比率指标（CTR、CVR、CPC、CPM、CPA、ROAS）必须由聚合后的分子与分母直接相除得到，严禁对各日比率直接取算术平均，否则会引入权重失真。

- **CTR (Click-Through Rate, 点击率)**：`CTR = Clicks / Impressions`。衡量曝光向点击的转化效率，反映素材吸引力、受众相关性与广告位质量。
- **CVR (Conversion Rate, 转化率)**：`CVR = Conversions / Clicks`。衡量点击后的落地页体验、商品/应用匹配度及后链路转化流程是否顺畅。
- **CPC (Cost Per Click, 单次点击成本)**：`CPC = Spend / Clicks`，反映流量点击获取单价。
- **CPM (Cost Per Mille, 千次曝光成本)**：`CPM = Spend / Impressions * 1000`，衡量竞价曝光价格水平，与 `CPC`、`CTR` 满足恒等式 `CPM ≈ CPC * CTR * 1000`。
- **CPA (Cost Per Action/Acquisition, 单次转化成本)**：`CPA = Spend / Conversions`，也等价于 `CPC / CVR`。
- **ROAS (Return On Ad Spend, 广告支出回报率)**：`ROAS = Revenue / Spend`，衡量单位广告消耗带来的归因收入。

## 指标联动与分母为 0 边界原则

拆解 `CPA = CPC / CVR = (CPM / 1000) / (CTR * CVR)` 可以快速定位成本波动来源：
1. 若 `CTR` 下降而 `CVR` 与 `CPC` 稳定，通常指向前链路曝光质量、素材吸引力或受众匹配度下降；在按点击计费下 `CPC` 可能变化不大，但曝光利用效率（`eCPM` 竞争力）会降低。
2. 若 `CVR` 下降而 `CTR` 稳定，直接推高 `CPA = CPC / CVR` 并拉低 `ROAS`，问题多集中在点击后的落地页性能、转化漏斗、人群意图偏差或转化回传归因。
3. 当 `Impressions = 0`、`Clicks = 0`、`Conversions = 0` 或 `Spend = 0` 时，对应比率指标在数学上未定义（`Undefined / N/A`），诊断系统应避免输出无穷大或强行插值，而在样本量过小时返回 `Insufficient Evidence`。
