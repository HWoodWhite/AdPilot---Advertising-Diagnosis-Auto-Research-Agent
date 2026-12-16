---
doc_id: kb_06_attribution
title: 广告归因窗口、转化延迟与数据质量核验
source_type: curated_educational_reference
source_note: 基于公开移动广告归因（MMP）与数字营销测量标准概念整理（教学与演示用途）
version: "1.0.0"
topics:
  - Attribution
  - 归因
  - 归因窗口
  - 转化延迟
  - Conversion Delay
  - Pixel
  - SDK
---

## 归因模型与归因窗口 (Attribution Window)

- **点击归因 (Click-Through Attribution, CTA)** vs **曝光归因 (View-Through Attribution, VTA)**：CTA 将点击后窗口期内（如 7 天或 28 天）发生的转化归因于对应广告点击；VTA 允许在未点击但发生过曝光后的短窗口内（如 24 小时）归因转化，需注意 VTA 往往会放大高曝光低意图广告的表观转化。
- **常见归因法则**：末次点击归因（Last-Click）、多触点线性/时间衰减归因、以及基于增量的实验归因（Incrementality / Geo-Lift Testing）。在评估 ROAS 真实增量时，平台表观归因可能高估自然转化用户，必要时需通过 Holdout Ghost Ads 测量真实增量。

## 转化延迟 (Conversion Delay) 与追踪异常排查

1. **转化延迟偏差**：若观察窗口刚好截止到“今天/昨天”，由于部分点击用户在 1–7 天后才完成激活或下单，最近 1–2 天的 `CVR` 与 `ROAS` 常出现“假性下滑”（Right-Censoring 截断效应）。诊断近期突发 CVR 下降时，应区分“转化延迟”与“实时漏斗损坏”。
2. **回传链路与埋点完整性检查**：
   - 当 `landing_page_views / clicks` 正常但 `conversions / clicks` 突降时，排查第三方 MMP（AppsFlyer/Adjust 等）或网页 Pixel 回传延迟、事件去重键失效、参数大小写变更。
   - 若同时观测到 `clicks > impressions` 异常行，提示曝光去重口径与点击监控口径不一致、存在刷量/重放点击，或日志拼接延迟，数据质量模块应显式发出警告后再分析指标。
