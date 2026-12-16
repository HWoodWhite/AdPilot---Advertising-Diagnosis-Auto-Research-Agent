"""Auto Research experiment planner generating grounded, falsifiable A/B proposals."""

from __future__ import annotations

from adpilot.research.power import estimate_proportion_sample_size
from adpilot.schemas.anomaly import AnomalyReport, AnomalyType, FunnelStage
from adpilot.schemas.metrics import DimensionBreakdownResult, MetricSummary
from adpilot.schemas.report import ExperimentPlan


class AutoResearchPlanner:
    """Generates structured, falsifiable experiment plans from deterministic evidence."""

    @staticmethod
    def generate_plans(
        anomaly_report: AnomalyReport,
        metric_summary: MetricSummary,
        breakdowns: list[DimensionBreakdownResult],
        language: str = "zh",
        relative_mde: float = 0.10,
    ) -> list[ExperimentPlan]:
        detected = anomaly_report.detected_anomalies
        detected_types = {a.anomaly_type for a in detected}

        days_observed = max(1, anomaly_report.observations[0].current_days) if anomaly_report.observations else 7
        # Use current-period daily impressions/clicks when available, else overall summary
        daily_impr = metric_summary.impressions / max(1, days_observed)
        daily_clicks = metric_summary.clicks / max(1, days_observed)

        # If metric_summary spanned the full dataset, refine daily rate from anomaly sample sizes
        ctr_obs = next((o for o in anomaly_report.observations if o.metric == "ctr"), None)
        cvr_obs = next((o for o in anomaly_report.observations if o.metric == "cvr"), None)
        if ctr_obs and ctr_obs.current_days > 0 and ctr_obs.sample_size_current > 0:
            daily_impr = ctr_obs.sample_size_current / ctr_obs.current_days
        if cvr_obs and cvr_obs.current_days > 0 and cvr_obs.sample_size_current > 0:
            daily_clicks = cvr_obs.sample_size_current / cvr_obs.current_days

        disclaimer = (
            "免责声明：本实验方案仅用于验证候选根因假设与观测指标变化，不保证一定能提升业务 ROI 或线上转化收益。"
            if language == "zh"
            else "Disclaimer: This experiment plan tests a falsifiable diagnostic hypothesis and does NOT guarantee ROI or business lift."
        )

        # Case 1: Insufficient Evidence across key metrics -> Data collection / observation extension plan
        if not detected and len(anomaly_report.insufficient_evidence_metrics) >= 4:
            est = estimate_proportion_sample_size(
                metric_name="CTR",
                baseline_rate=metric_summary.ctr,
                relative_mde=relative_mde,
                daily_traffic=daily_impr,
                language=language,
            )
            return [
                ExperimentPlan(
                    title=(
                        "冷启动样本积累与基线观测扩展计划"
                        if language == "zh"
                        else "Cold-Start Sample Accumulation & Baseline Observation Plan"
                    ),
                    hypothesis=(
                        "当前样本量与观测天数不足以区分真实效果变化与随机波动；延长观测窗口或合并高层级流量后，可形成可靠基线。"
                        if language == "zh"
                        else "Current sample size and observation days are insufficient to separate signal from noise; extending observation or pooling traffic will establish a testable baseline."
                    ),
                    funnel_stage=FunnelStage.bidding_pacing,
                    evidence=[
                        m.insufficient_evidence_reason or m.factual_summary
                        for m in anomaly_report.insufficient_evidence_metrics[:3]
                    ],
                    experiment_design=(
                        "保持当前出价与创意配置稳定，避免在学习期内频繁改动；每日追踪曝光/点击/转化累计量及 SRM 校验。"
                        if language == "zh"
                        else "Hold bidding and creative settings stable during learning phase; track cumulative impressions/clicks/conversions daily until power thresholds are met."
                    ),
                    primary_metric="CTR / CVR 样本达标进度 (Sample Threshold Completion)",
                    guardrail_metrics=["Spend Pacing", "CPA", "Frequency"],
                    sample_size_estimate=est,
                    expected_interpretation=(
                        "待每组曝光与转化达到预设最小样本门禁后，再重新运行异常检测与显著性检验；若期间 CPA 远超容忍阈值，触发预算保护。"
                        if language == "zh"
                        else "Re-run anomaly detection once minimum sample thresholds are reached; trigger spend guardrails only if CPA breaches safety limits."
                    ),
                    rollback_criteria=(
                        "若连续 3 日消耗超预算或出现明显无效点击异常，立即暂停扩量排查流量质量。"
                        if language == "zh"
                        else "Pause scaling and audit traffic quality if spend pacing exceeds cap or invalid click ratio spikes for 3 consecutive days."
                    ),
                    non_guarantee_disclaimer=disclaimer,
                )
            ]

        plans: list[ExperimentPlan] = []

        # Case 2: Mix-shift / Simpson's Paradox detected -> Stratification & Allocation Experiment
        mix_bd = next((b for b in breakdowns if b.simpsons_paradox_suspected or b.mix_shift_detected), None)
        if mix_bd is not None:
            metric_name = mix_bd.metric.upper()
            base_rate = (
                metric_summary.cvr if mix_bd.metric == "cvr" else metric_summary.ctr
            )
            daily_traf = daily_clicks if mix_bd.metric == "cvr" else daily_impr
            est = estimate_proportion_sample_size(
                metric_name=metric_name,
                baseline_rate=base_rate,
                relative_mde=relative_mde,
                daily_traffic=daily_traf,
                language=language,
            )
            top_seg = mix_bd.top_contributors[0].segment_value if mix_bd.top_contributors else "N/A"
            plans.append(
                ExperimentPlan(
                    title=(
                        f"基于 {mix_bd.dimension} 分层流量配额与出价隔离验证实验"
                        if language == "zh"
                        else f"Stratified Traffic Allocation & Bid Isolation Test by {mix_bd.dimension}"
                    ),
                    hypothesis=(
                        f"若将 {mix_bd.dimension} 切片（尤其是 {top_seg}）从共享预算池中拆分为独立出价/预算配额，可验证大盘 {metric_name} 下滑是否完全由低 {metric_name} 切片流量占比上升（Mix-Shift）引起。"
                        if language == "zh"
                        else f"If {mix_bd.dimension} segments (notably {top_seg}) are isolated into stratified budget/bid caps, we can verify whether aggregate {metric_name} decline is purely compositional mix-shift."
                    ),
                    funnel_stage=FunnelStage.traffic_mix_shift,
                    evidence=[mix_bd.summary_note],
                    experiment_design=(
                        f"采用 Campaign / Geo 分层对照实验：Control 组维持现有统一混投分配，Treatment 组按 {mix_bd.dimension} 锁定高/低效切片预算上限，开启 SRM 分流监控，持续 7–14 天。"
                        if language == "zh"
                        else f"Run a stratified split test across {mix_bd.dimension}: Control keeps pooled allocation while Treatment enforces segment-level budget caps with SRM checks over 7–14 days."
                    ),
                    primary_metric=f"Blended {metric_name} & Segment-Weighted {metric_name}",
                    guardrail_metrics=["Total Conversions", "ROAS", "CPA", "Spend Pacing"],
                    sample_size_estimate=est,
                    expected_interpretation=(
                        f"若 Treatment 组各 {mix_bd.dimension} 内部 {metric_name} 保持稳定且大盘 {metric_name} 回升，则验证 Mix-Shift 假设；若子切片内部指标同步恶化，则需进一步排查创意或精排校准。"
                        if language == "zh"
                        else f"Confirmed if within-{mix_bd.dimension} {metric_name} holds steady and blended {metric_name} recovers under capped mix; refuted if segment-level rates deteriorate."
                    ),
                    rollback_criteria=(
                        "若分流后总转化量下滑 > 15% 或出现显著 SRM（p < 0.01），立即回滚预算锁定。"
                        if language == "zh"
                        else "Rollback budget caps if total conversions drop > 15% or SRM chi-square p < 0.01."
                    ),
                    non_guarantee_disclaimer=disclaimer,
                )
            )

        # Case 3: CTR drop (and not purely mix-shift) -> Creative Refresh + Frequency Cap Test
        if AnomalyType.ctr_drop in detected_types and mix_bd is None:
            ctr_obs_det = next(a for a in detected if a.anomaly_type == AnomalyType.ctr_drop)
            est = estimate_proportion_sample_size(
                metric_name="CTR",
                baseline_rate=ctr_obs_det.baseline_value,
                relative_mde=relative_mde,
                daily_traffic=daily_impr,
                language=language,
            )
            cr_bd = next((b for b in breakdowns if b.dimension == "creative_id"), None)
            top_cr = cr_bd.top_contributors[0].segment_value if (cr_bd and cr_bd.top_contributors) else "top declining creative"
            plans.append(
                ExperimentPlan(
                    title=(
                        f"新素材轮换与频控上限 A/B 验证（针对 {top_cr}）"
                        if language == "zh"
                        else f"Creative Refresh & Frequency Cap A/B Experiment ({top_cr})"
                    ),
                    hypothesis=(
                        f"如果针对高疲劳切片（{top_cr}）引入新素材变体或收紧单用户曝光频控，CTR 将相较于对照组出现可检测回升，且不损伤后链路 CVR。"
                        if language == "zh"
                        else f"If refreshed creative variants and/or stricter per-user frequency caps are applied to {top_cr}, CTR will recover significantly vs control without degrading downstream CVR."
                    ),
                    funnel_stage=FunnelStage.creative,
                    evidence=[ctr_obs_det.factual_summary] + ([cr_bd.summary_note] if cr_bd else []),
                    experiment_design=(
                        "采用用户级或广告组均分 A/B 实验（50/50 Split，排除学习期前 24 小时冷启动波动）：Control 组保留现有素材与频控；Treatment 组注入 2 套新前 3 秒钩子素材并设置动态频控上限，检验 SRM 后运行 7–14 天。"
                        if language == "zh"
                        else "50/50 user/ad-group split test (excluding initial 24h learning): Control keeps existing creative/frequency; Treatment rotates 2 refreshed creative hooks with tighter frequency cap over 7–14 days with SRM validation."
                    ),
                    primary_metric="CTR (Clicks / Impressions)",
                    guardrail_metrics=["CVR", "CPA", "ROAS", "Spend Pacing", "Negative Feedback Rate"],
                    sample_size_estimate=est,
                    expected_interpretation=(
                        "若 Treatment 组 CTR 相对提升 >= 10%（p < 0.05）且 CVR、CPA 护栏无恶化，则支持素材疲劳假设并推进全量轮换；若 CTR 无显著差异，转向排查精排 pCTR 校准或混排降权。"
                        if language == "zh"
                        else "Supports creative-fatigue hypothesis if CTR lifts >=10% relative (p<0.05) with stable CVR/CPA guardrails; if null, pivot investigation to Ranking pCTR calibration or Reranking."
                    ),
                    rollback_criteria=(
                        "若实验组 CPA 上升 > 20% 或 CVR 下降 > 15% 且持续 48 小时，立即中止实验。"
                        if language == "zh"
                        else "Abort experiment if treatment CPA spikes >20% or CVR drops >15% over 48 hours."
                    ),
                    non_guarantee_disclaimer=disclaimer,
                )
            )

        # Case 4: CVR drop -> Landing Page / Tracking Diagnostic A/B Test
        if AnomalyType.cvr_drop in detected_types:
            cvr_obs_det = next(a for a in detected if a.anomaly_type == AnomalyType.cvr_drop)
            est = estimate_proportion_sample_size(
                metric_name="CVR",
                baseline_rate=cvr_obs_det.baseline_value,
                relative_mde=relative_mde,
                daily_traffic=daily_clicks,
                language=language,
            )
            dev_bd = next((b for b in breakdowns if b.dimension == "device"), None)
            top_dev = dev_bd.top_contributors[0].segment_value if (dev_bd and dev_bd.top_contributors) else "affected device"
            plans.append(
                ExperimentPlan(
                    title=(
                        f"后链路落地页性能与归因回传对照验证（聚焦 {top_dev}）"
                        if language == "zh"
                        else f"Post-Click Landing Page & Attribution Integrity Split Test ({top_dev})"
                    ),
                    hypothesis=(
                        f"如果修复 {top_dev} 落地页首屏加载/表单链路（并核验 Pixel/MMP 回传一致性），点击至转化率（CVR）与 Landing Page View Rate 将在实验组显著恢复。"
                        if language == "zh"
                        else f"If post-click landing-page latency/UX issues on {top_dev} are resolved (alongside pixel/MMP tracking parity), CVR and LP view rate will recover in treatment."
                    ),
                    funnel_stage=FunnelStage.post_click_lp,
                    evidence=[cvr_obs_det.factual_summary] + ([dev_bd.summary_note] if dev_bd else []),
                    experiment_design=(
                        "先完成归因窗口延迟排查与 Pixel/MMP 实时日志对账，确认非回传故障后，在点击后采用 50/50 落地页路由分流实验（Control：现网落地页；Treatment：轻量化/修复版落地页），校验点击量 SRM 均衡后运行。"
                        if language == "zh"
                        else "After auditing attribution delay and MMP/pixel logs, run a 50/50 post-click landing-page split test (Control: current LP; Treatment: optimized/fixed LP) with click-level SRM verification."
                    ),
                    primary_metric="CVR (Conversions / Clicks)",
                    guardrail_metrics=["Landing Page View Rate", "CPA", "ROAS", "Bounce Rate"],
                    sample_size_estimate=est,
                    expected_interpretation=(
                        "若 Treatment 组 LP View Rate 与 CVR 同步提升且统计显著（p < 0.05），证实后链路承载瓶颈；若仅归因回传延迟导致，补全历史转化窗口后重算基线。"
                        if language == "zh"
                        else "Confirmed if LP View Rate and CVR both recover significantly (p<0.05); if caused by conversion delay, re-evaluate with matured attribution window."
                    ),
                    rollback_criteria=(
                        "若 Treatment 页面报错率升高或支付转化中断，立即切回 Control 落地页。"
                        if language == "zh"
                        else "Immediate rollback to Control LP if HTTP 5xx errors or checkout failures increase."
                    ),
                    non_guarantee_disclaimer=disclaimer,
                )
            )

        # Case 5: Spend / CPA spike / ROAS drop (without CVR drop) -> Bidding & Auction Calibration Test
        if (
            AnomalyType.spend_spike in detected_types
            or AnomalyType.cpa_spike in detected_types
            or AnomalyType.roas_drop in detected_types
        ) and AnomalyType.cvr_drop not in detected_types:
            est = estimate_proportion_sample_size(
                metric_name="CTR_proxy_or_CVR",
                baseline_rate=metric_summary.cvr or metric_summary.ctr,
                relative_mde=relative_mde,
                daily_traffic=daily_clicks if metric_summary.cvr else daily_impr,
                language=language,
            )
            plans.append(
                ExperimentPlan(
                    title=(
                        "出价约束（Target CPA / Bid Cap）与预算平滑对照实验"
                        if language == "zh"
                        else "Bidding Constraint (Target CPA / Bid Cap) & Pacing Split Test"
                    ),
                    hypothesis=(
                        "如果对高 CPC 广告组实施更严格的 Target CPA 约束或收紧 Pacing 倍数以避开高竞争边缘竞价，CPC 与 CPA 膨胀将得到抑制，同时观察曝光/转化规模的权衡。"
                        if language == "zh"
                        else "Applying tighter Target CPA / Bid Cap constraints and conservative pacing will curb CPC/CPA inflation while quantifying the delivery-volume tradeoff."
                    ),
                    funnel_stage=FunnelStage.bidding_pacing,
                    evidence=[
                        a.factual_summary
                        for a in detected
                        if a.anomaly_type
                        in {AnomalyType.spend_spike, AnomalyType.cpa_spike, AnomalyType.roas_drop}
                    ],
                    experiment_design=(
                        "采用随机化广告组级或 Geo/Time-Switchback 对照实验（减少共享预算自竞争）：Control 维持现行出价策略；Treatment 实施阶梯 Bid Cap / 目标 CPA 回调 10%–15%，持续观察 7–14 天。"
                        if language == "zh"
                        else "Run an ad-group or Geo/Time-Switchback test to minimize auction cannibalization: Control keeps current bidding; Treatment applies a 10–15% tighter bid/Target-CPA cap over 7–14 days."
                    ),
                    primary_metric="CPA (Spend / Conversions) & ROAS (Revenue / Spend)",
                    guardrail_metrics=["Conversions Volume", "Impressions", "Auction Win Rate", "Spend Pacing"],
                    sample_size_estimate=est,
                    expected_interpretation=(
                        "评估 Treatment 组是否在不损失核心转化量（>20%）的前提下将 CPA 拉回目标区间；据此确定竞价成本上涨究竟源自内部出价激进还是外部竞品抬价。"
                        if language == "zh"
                        else "Evaluate whether Treatment restores CPA within target without losing >20% conversions, isolating internal bid aggressiveness vs external auction inflation."
                    ),
                    rollback_criteria=(
                        "若 Treatment 组触发严重缩量（日均曝光下跌 > 40% 且无转化），立即放宽出价上限。"
                        if language == "zh"
                        else "Relax bid cap immediately if daily impressions collapse >40% with zero conversions."
                    ),
                    non_guarantee_disclaimer=disclaimer,
                )
            )

        # Case 6: Impressions drop -> Recall / Targeting / Bid Floor Recovery Test
        if AnomalyType.impressions_drop in detected_types:
            est = estimate_proportion_sample_size(
                metric_name="CTR",
                baseline_rate=metric_summary.ctr,
                relative_mde=relative_mde,
                daily_traffic=daily_impr,
                language=language,
            )
            ag_bd = next((b for b in breakdowns if b.dimension == "ad_group_id"), None)
            top_ag = ag_bd.top_contributors[0].segment_value if (ag_bd and ag_bd.top_contributors) else "affected ad group"
            plans.append(
                ExperimentPlan(
                    title=(
                        f"召回扩量与竞价胜率恢复验证实验（聚焦 {top_ag}）"
                        if language == "zh"
                        else f"Recall Expansion & Auction Win-Rate Recovery Experiment ({top_ag})"
                    ),
                    hypothesis=(
                        f"若在确认无审核拒登或预算耗尽后，针对掉量广告组（{top_ag}）适度放宽定向过滤或微调出价底线，曝光量与 auction_win_rate 将在护栏 CPA 内恢复。"
                        if language == "zh"
                        else f"After ruling out policy blocks or budget caps, relaxing narrow targeting filters or raising bid floors on {top_ag} will restore impressions and win rate within CPA guardrails."
                    ),
                    funnel_stage=FunnelStage.recall,
                    evidence=[
                        a.factual_summary
                        for a in detected
                        if a.anomaly_type == AnomalyType.impressions_drop
                    ]
                    + ([ag_bd.summary_note] if ag_bd else []),
                    experiment_design=(
                        "先排查广告审核状态、定向交集规则与日预算耗尽时间；随后对掉量切片设置对比组（Control 保持原配置；Treatment 放宽辅助定向约束或小幅提高竞争出价），监控曝光恢复与边际转化成本。"
                        if language == "zh"
                        else "First audit policy approvals, targeting exclusions, and budget exhaustion; then test Control vs Treatment (relaxed audience filters or modest bid boost) tracking delivery vs marginal CPA."
                    ),
                    primary_metric="Daily Impressions & Auction Win Rate",
                    guardrail_metrics=["CPA", "ROAS", "CTR", "CVR"],
                    sample_size_estimate=est,
                    expected_interpretation=(
                        "若曝光恢复且边际 CPA 未超目标，证实上游召回/出价竞争力不足；若 CPA 显著超标，说明原过滤流量确为低效库存。"
                        if language == "zh"
                        else "Confirmed if impressions recover within CPA guardrails; if CPA deteriorates sharply, the filtered inventory was low-value."
                    ),
                    rollback_criteria=(
                        "若放宽定向后 CPA 超标 > 25% 且 ROAS 跌破盈亏线，回滚定向调整。"
                        if language == "zh"
                        else "Rollback targeting expansion if CPA spikes >25% or ROAS falls below breakeven."
                    ),
                    non_guarantee_disclaimer=disclaimer,
                )
            )

        return plans
