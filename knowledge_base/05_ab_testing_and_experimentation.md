---
doc_id: kb_05_ab_testing
title: 广告 A/B 实验设计、统计功效与样本量规划
source_type: curated_educational_reference
source_note: 基于公开在线受控实验（Controlled Experiments）与广告实验统计学标准方法整理
version: "1.0.0"
topics:
  - A/B Testing
  - 实验设计
  - MDE
  - 样本量
  - Statistical Power
  - Guardrail Metrics
  - SRM
  - 广告实验
---

## 实验分流单位与常见偏差控制

在广告投放与推荐系统迭代中，选择合适的随机化单位（Randomization Unit）是保证因果推断有效性的基础：
- **用户级分流 (User-level Split)**：适用于验证精排模型改动、混排策略或跨曝光频控，避免同一用户同时看到实验组和对照组造成污染。
- **广告组/创意轮播或预算均分测试 (Campaign / Split Test)**：适用于素材对比（Creative Refresh）、出价策略对比及落地页 A/B 测试；需警惕预算共享导致的内部竞价互相抢量（Cannibalization）。
- **SRM 检查 (Sample Ratio Mismatch)**：实验启动后应首先校验实验组与对照组实际曝光/请求流量比例是否符合预设分流比例（如 50/50 卡方检验），若出现 SRM 则实验结论无效。
- **新奇效应与学习期 (Novelty Effect & Learning Phase)**：新创意或新出价模型初期表现可能偏离稳态，通常需覆盖至少 7–14 天完整周周期。

## MDE、统计功效 (Power) 与 Guardrail 指标设计

1. **样本量与最小可检出效应 (MDE)**：
   - 对比例指标（如 `CTR`、`CVR`），在双侧显著性水平 $\alpha=0.05$ 与检验功效 $1-\beta=0.80$ 下，所需每组样本量与基线转化率 $p_1$ 及目标绝对差值 $\Delta = p_2 - p_1$ 的平方成反比：$n \propto \frac{p(1-p)}{\Delta^2}$。
   - 若某 Campaign 日均点击量或曝光量过低，导致按当前流量推算需超过 28 天才能检出 10% 相对提升，则应判定当前流量不足以支持细粒度 A/B 测试，需改用合并流量池或更大 MDE 指标。
2. **Primary Metric 与 Guardrail Metrics（护栏指标）**：
   - **Primary Metric** 必须与假设改变的漏斗环节直接对齐（如素材疲劳测试的主指标为 `CTR` 或 `IPM`，落地页测试主指标为 `CVR`）。
   - **Guardrail Metrics** 用于防止局部优化伤害全局生态或预算效率：典型护栏包括 `CPA` 上限、`ROAS` 下限、`Spend Pacing` 偏差、`Frequency` 上限及广告曝光完成率。
3. **预设判定标准与严谨表述**：实验前应明确“支持假设 / 推翻假设 / 样本不足无定论”的判断阈值与回滚条件（Rollback Criteria），绝不在实验验证前宣称某项调整“必然提升 ROI”。
