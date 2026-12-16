"""AdPilot Interactive Streamlit Web Demo."""

from __future__ import annotations

from pathlib import Path
import sys
import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure src/ is importable if launched directly from repo root
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from adpilot.agent.graph import AdPilotAgent
from adpilot.analytics.breakdown import analyze_dimension_breakdown
from adpilot.analytics.engine import AnalyticsEngine
from adpilot.anomaly.detector import AnomalyDetector
from adpilot.config import get_settings
from adpilot.data.store import AdDataStore
from adpilot.observability.tracer import AdPilotTracer
from adpilot.rag.retriever import AdKnowledgeRetriever
from adpilot.reporting.markdown import render_markdown_report
from adpilot.research.literature import LiteratureResearcher
from adpilot.schemas.anomaly import AnomalyStatus
from adpilot.schemas.report import DiagnosisReport


@st.cache_resource
def get_retriever() -> AdKnowledgeRetriever:
    return AdKnowledgeRetriever()


@st.cache_resource
def get_literature() -> LiteratureResearcher:
    return LiteratureResearcher()


@st.cache_resource
def load_builtin_store(kind: str) -> AdDataStore:
    cfg = get_settings()
    path = cfg.edge_data_path if kind == "edge_cases" else cfg.default_data_path
    return AdDataStore.from_csv_path(path, is_synthetic=True)


def _fmt_pct(v: float | None) -> str:
    return f"{v:.2%}" if v is not None else "N/A"


def _fmt_num(v: float | None, prefix: str = "", dec: int = 2) -> str:
    return f"{prefix}{v:,.{dec}f}" if v is not None else "N/A"


def main() -> None:
    st.set_page_config(
        page_title="AdPilot — Multi-Agent Advertising Diagnosis & Auto Research",
        page_icon="📊",
        layout="wide",
    )

    cfg = get_settings()
    retriever = get_retriever()
    literature = get_literature()
    tracer = AdPilotTracer(settings=cfg)

    st.title("AdPilot — 广告投放诊断与 Multi-Agent Auto Research")
    st.caption(
        "声明：内置示例数据与知识库均为公开原理与合成教学数据（Synthetic Teaching Data），不代表任何公司内部生产系统、真实广告数据或线上参数。"
    )

    # ---------------- Sidebar: Data Source & Mode ----------------
    with st.sidebar:
        st.header("1. 数据源与运行模式")
        data_source = st.radio(
            "选择数据集",
            options=[
                "内置合成示例数据 (45天, 7个Campaign)",
                "内置边界异常数据 (Edge Cases)",
                "上传自定义广告 CSV",
            ],
        )

        store: AdDataStore
        uploaded_bytes: bytes | None = None
        uploaded_name: str = "uploaded.csv"

        if data_source == "上传自定义广告 CSV":
            uploaded = st.file_uploader("上传广告投放 CSV", type=["csv"])
            if uploaded is not None:
                uploaded_bytes = uploaded.getvalue()
                uploaded_name = uploaded.name
                try:
                    store = AdDataStore.from_csv_bytes(
                        uploaded_bytes, source_name=uploaded_name, is_synthetic=False
                    )
                    st.success(f"已加载 `{uploaded_name}` ({store.quality_summary.valid_rows} 行)")
                except Exception as exc:
                    st.error(f"CSV 校验失败：{exc}")
                    store = load_builtin_store("sample")
            else:
                st.info("请上传包含 12 个核心字段的 CSV，当前暂用内置示例数据预览。")
                store = load_builtin_store("sample")
        elif data_source == "内置边界异常数据 (Edge Cases)":
            store = load_builtin_store("edge_cases")
        else:
            store = load_builtin_store("sample")

        st.divider()
        st.header("2. 筛选条件")
        campaigns = store.list_campaigns()
        camp_options = ["ALL_CAMPAIGNS"] + [c["campaign_id"] for c in campaigns]
        camp_labels = {
            c["campaign_id"]: f"{c['campaign_id']} ({c['campaign_name']})"
            for c in campaigns
        }
        selected_camp = st.selectbox(
            "Campaign",
            options=camp_options,
            format_func=lambda x: "全部 Campaign (ALL)" if x == "ALL_CAMPAIGNS" else camp_labels.get(x, x),
        )
        cid_filter = None if selected_camp == "ALL_CAMPAIGNS" else selected_camp

        d_min_str, d_max_str = store.date_bounds(cid_filter)
        date_start_str: str | None = d_min_str
        date_end_str: str | None = d_max_str
        if d_min_str and d_max_str:
            d_min = pd.to_datetime(d_min_str).date()
            d_max = pd.to_datetime(d_max_str).date()
            if d_min < d_max:
                picked = st.date_input(
                    "日期范围",
                    value=(d_min, d_max),
                    min_value=d_min,
                    max_value=d_max,
                )
                if isinstance(picked, tuple) and len(picked) == 2:
                    date_start_str = picked[0].isoformat()
                    date_end_str = picked[1].isoformat()
            else:
                st.caption(f"单日数据：{d_min_str}")

        countries = ["ALL"] + store.available_filter_values("country")
        sel_country = st.selectbox("Country", options=countries)
        country_filter = None if sel_country == "ALL" else sel_country

        devices = ["ALL"] + store.available_filter_values("device")
        sel_device = st.selectbox("Device", options=devices)
        device_filter = None if sel_device == "ALL" else sel_device

        st.divider()
        st.header("3. 执行引擎与 P2 能力设置")
        exec_backend = st.radio(
            "调用链路",
            options=["本地直连核心引擎 (Recommended)", "连接独立 FastAPI 服务"],
        )
        api_url = cfg.adp_api_url
        if exec_backend == "连接独立 FastAPI 服务":
            api_url = st.text_input("FastAPI URL", value=cfg.adp_api_url)

        llm_mode_choice = st.selectbox(
            "Agent 推理模式",
            options=[
                "auto (有 Key 启用 LLM，无 Key 自动走确定性模式)",
                "deterministic (强制确定性无 Key 模式)",
                "llm (使用 LLM_API_KEY + Validate/Repair)",
            ],
        )
        mode_arg = None
        if llm_mode_choice.startswith("deterministic"):
            mode_arg = "deterministic"
        elif llm_mode_choice.startswith("llm"):
            mode_arg = "llm"

        enable_live_arxiv = st.checkbox(
            "启用实时 ArXiv 文献增量检索",
            value=cfg.enable_live_arxiv,
            help="默认使用已核验的 12 篇 ArXiv 离线文献索引（确定性可复现）；勾选后追加实时 ArXiv Atom API 查询。",
        )

        st.caption(
            f"LLM Key: {'已配置' if cfg.has_llm_key else '未配置 (无Key模式)'} | "
            f"Langfuse: {'已配置' if cfg.has_langfuse_keys else '本地JSONL'} | "
            f"KB: {len(retriever.chunks)} | 文献库: {literature.catalog_size}"
        )

    # ---------------- Data Quality & Core Metrics ----------------
    qs = store.quality_summary
    if qs.warnings:
        with st.expander(f"数据质量告警 ({len(qs.warnings)} 条)", expanded=False):
            for w in qs.warnings:
                st.warning(w)

    filtered_df = store.query_filtered(
        campaign_id=cid_filter,
        country=country_filter,
        device=device_filter,
        date_start=date_start_str,
        date_end=date_end_str,
    )
    summary = AnalyticsEngine.compute_metrics(filtered_df)

    st.subheader(
        f"核心投放指标概览 — {selected_camp}"
        + (f" ({date_start_str} ~ {date_end_str})" if date_start_str else "")
    )
    r1 = st.columns(6)
    r1[0].metric("Impressions", f"{summary.impressions:,}")
    r1[1].metric("Clicks", f"{summary.clicks:,}")
    r1[2].metric("Conversions", f"{summary.conversions:,}")
    r1[3].metric("Spend", f"${summary.spend:,.2f}")
    r1[4].metric("Revenue", f"${summary.revenue:,.2f}")
    r1[5].metric("ROAS", _fmt_num(summary.roas))

    r2 = st.columns(6)
    r2[0].metric("CTR", _fmt_pct(summary.ctr))
    r2[1].metric("CVR", _fmt_pct(summary.cvr))
    r2[2].metric("CPC", _fmt_num(summary.cpc, prefix="$"))
    r2[3].metric("CPM", _fmt_num(summary.cpm, prefix="$"))
    r2[4].metric("CPA", _fmt_num(summary.cpa, prefix="$"))
    r2[5].metric(
        "LP View / Freq",
        f"{_fmt_pct(summary.lp_view_rate)} | {_fmt_num(summary.avg_frequency, dec=1)}",
    )

    tab_trends, tab_agent, tab_rag, tab_traces = st.tabs(
        [
            "趋势图与高级异常检测",
            "Multi-Agent 诊断与文献研究",
            "广告知识库与文献检索",
            "可观测性与链路追踪 (Langfuse / Local)",
        ]
    )

    # ---------------- Tab 1: Trends & Anomalies ----------------
    with tab_trends:
        if len(filtered_df) == 0:
            st.warning("当前筛选条件下无数据。")
        else:
            daily_rows = AnalyticsEngine.aggregate_by_dimension(filtered_df, ["date"])
            daily_plot_df = pd.DataFrame(
                [
                    {
                        "date": r.dimensions["date"],
                        "impressions": r.metrics.impressions,
                        "clicks": r.metrics.clicks,
                        "conversions": r.metrics.conversions,
                        "spend": r.metrics.spend,
                        "revenue": r.metrics.revenue,
                        "ctr_pct": (r.metrics.ctr * 100.0) if r.metrics.ctr is not None else None,
                        "cvr_pct": (r.metrics.cvr * 100.0) if r.metrics.cvr is not None else None,
                        "cpa": r.metrics.cpa,
                        "roas": r.metrics.roas,
                    }
                    for r in daily_rows
                ]
            )

            c_left, c_right = st.columns(2)
            with c_left:
                fig_rates = go.Figure()
                fig_rates.add_trace(
                    go.Scatter(
                        x=daily_plot_df["date"],
                        y=daily_plot_df["ctr_pct"],
                        mode="lines+markers",
                        name="CTR (%)",
                    )
                )
                fig_rates.add_trace(
                    go.Scatter(
                        x=daily_plot_df["date"],
                        y=daily_plot_df["cvr_pct"],
                        mode="lines+markers",
                        name="CVR (%)",
                    )
                )
                fig_rates.update_layout(
                    title="CTR (%) 与 CVR (%) 日趋势",
                    xaxis_title="Date",
                    yaxis_title="Rate (%)",
                    height=340,
                )
                st.plotly_chart(fig_rates, use_container_width=True)

            with c_right:
                fig_cost = go.Figure()
                fig_cost.add_trace(
                    go.Bar(
                        x=daily_plot_df["date"],
                        y=daily_plot_df["spend"],
                        name="Spend ($)",
                        opacity=0.65,
                    )
                )
                fig_cost.add_trace(
                    go.Scatter(
                        x=daily_plot_df["date"],
                        y=daily_plot_df["cpa"],
                        mode="lines+markers",
                        name="CPA ($)",
                        yaxis="y2",
                    )
                )
                fig_cost.update_layout(
                    title="Spend ($) 与 CPA ($) 日趋势",
                    xaxis_title="Date",
                    yaxis=dict(title="Spend ($)"),
                    yaxis2=dict(title="CPA ($)", overlaying="y", side="right"),
                    height=340,
                )
                st.plotly_chart(fig_cost, use_container_width=True)

            st.markdown("### 异常检测结果（严格区分 Observed Anomaly 与 Verified Root Cause）")
            anom_report = AnomalyDetector.detect(
                filtered_df,
                scope=selected_camp,
                reference_end_date=date_end_str,
            )
            st.info(
                f"基线窗口：`{anom_report.baseline_start}` ~ `{anom_report.baseline_end}` | "
                f"当前窗口：`{anom_report.current_start}` ~ `{anom_report.current_end}` | "
                f"**Verified Root Cause**: `{anom_report.verified_root_cause}` (`{anom_report.verification_status}`)"
            )

            obs_table = [
                {
                    "Metric": o.metric.upper(),
                    "Rule": o.anomaly_type.value,
                    "Status": o.status.value,
                    "Baseline": round(o.baseline_value, 4) if o.baseline_value is not None else None,
                    "Current": round(o.current_value, 4) if o.current_value is not None else None,
                    "Pct Change": f"{o.pct_change:+.1%}" if o.pct_change is not None else "N/A",
                    "Z-Score": round(o.z_score, 2) if o.z_score is not None else None,
                    "MAD Z": round(o.modified_z_score, 2) if o.modified_z_score is not None else None,
                    "EWMA": o.ewma_breach,
                    "CUSUM CP": o.cusum_changepoint_date or "-",
                    "Seasonal Z": round(o.seasonal_z_score, 2) if o.seasonal_z_score is not None else None,
                    "IQR Breach": o.iqr_breach,
                    "Triggered Methods": ", ".join(o.detection_methods_triggered) or "-",
                    "Note / Reason": o.insufficient_evidence_reason or o.change_start_date or "Normal",
                }
                for o in anom_report.observations
            ]
            st.dataframe(pd.DataFrame(obs_table), use_container_width=True)

            # Dimension Mix-Shift Breakdown Explorer
            if anom_report.baseline_start and anom_report.current_start:
                st.markdown("### 多维归因拆解与 Mix-Shift / 辛普森悖论检查")
                b_col1, b_col2 = st.columns(2)
                bd_dim = b_col1.selectbox(
                    "拆解维度", options=["country", "device", "creative_id", "ad_group_id"]
                )
                bd_metric = b_col2.selectbox(
                    "拆解指标", options=["ctr", "cvr", "cpa", "roas", "impressions", "spend"]
                )
                bd = analyze_dimension_breakdown(
                    filtered_df,
                    dimension=bd_dim,  # type: ignore[arg-type]
                    metric=bd_metric,  # type: ignore[arg-type]
                    baseline_start=anom_report.baseline_start,
                    baseline_end=anom_report.baseline_end,
                    current_start=anom_report.current_start,
                    current_end=anom_report.current_end,
                )
                if bd.simpsons_paradox_suspected:
                    st.warning(f"辛普森悖论 / Mix-Shift 警示：{bd.summary_note}")
                else:
                    st.caption(bd.summary_note)
                if bd.top_contributors:
                    bd_df = pd.DataFrame([s.model_dump() for s in bd.top_contributors])
                    st.dataframe(
                        bd_df[
                            [
                                "segment_value",
                                "baseline_weight",
                                "current_weight",
                                "weight_delta",
                                "baseline_metric",
                                "current_metric",
                                "rate_contribution",
                                "mix_contribution",
                                "total_impact",
                            ]
                        ],
                        use_container_width=True,
                    )

    # ---------------- Tab 2: Multi-Agent Diagnosis & Auto Research ----------------
    with tab_agent:
        st.markdown("### 输入自然语言广告诊断问题")
        example_cols = st.columns(3)
        if example_cols[0].button("示例1：CMP_002 素材疲劳 CTR 下降"):
            st.session_state["diag_query"] = "请诊断 CMP_002 为什么最近 CTR 异常下降？并给出验证实验建议。"
        if example_cols[1].button("示例2：CMP_006 辛普森悖论 Mix-Shift"):
            st.session_state["diag_query"] = "CMP_006 整体 CTR 下滑了，是素材问题还是国家流量结构漂移（Mix-Shift）？"
        if example_cols[2].button("示例3：CMP_003 CVR 下降与落地页排查"):
            st.session_state["diag_query"] = "Why did CVR drop and CPA spike in CMP_003? Recommend an A/B test."

        example_cols2 = st.columns(3)
        if example_cols2[0].button("示例4：CMP_004 出价/CPC 飙升"):
            st.session_state["diag_query"] = "分析 CMP_004 最近 Spend 和 CPA 上升的原因，并规划实验。"
        if example_cols2[1].button("示例5：CMP_007 小样本冷启动"):
            st.session_state["diag_query"] = "诊断 CMP_007 的投放表现是否异常？"
        if example_cols2[2].button("示例6：知识库无答案拒答测试"):
            st.session_state["diag_query"] = "字节跳动内部生产环境的精排超参数权重是多少？"

        default_q = st.session_state.get(
            "diag_query",
            "请诊断当前选定 Campaign 的核心指标变化与异常，提出候选假设和可执行 A/B 实验建议。",
        )
        user_query = st.text_area("诊断问题（支持中文与英文提问）", value=default_q, height=85)

        if st.button("运行 Multi-Agent 诊断与自动研究", type="primary"):
            with st.spinner("正在执行 Supervisor -> Analyst -> Researcher -> ExperimentDesigner -> Critic 多智能体工作流..."):
                report: DiagnosisReport
                if exec_backend == "连接独立 FastAPI 服务":
                    dataset_id = "default" if data_source.startswith("内置合成") else "edge_cases"
                    if uploaded_bytes is not None:
                        up_resp = httpx.post(
                            f"{api_url.rstrip('/')}/datasets/upload",
                            files={"file": (uploaded_name, uploaded_bytes, "text/csv")},
                            timeout=30.0,
                        )
                        up_resp.raise_for_status()
                        dataset_id = up_resp.json()["dataset_id"]
                    diag_resp = httpx.post(
                        f"{api_url.rstrip('/')}/diagnose",
                        json={
                            "dataset_id": dataset_id,
                            "query": user_query,
                            "mode": mode_arg,
                            "campaign_id": cid_filter,
                            "country": country_filter,
                            "device": device_filter,
                            "date_start": date_start_str,
                            "date_end": date_end_str,
                            "enable_live_arxiv": enable_live_arxiv,
                        },
                        timeout=60.0,
                    )
                    diag_resp.raise_for_status()
                    report = DiagnosisReport.model_validate(diag_resp.json())
                else:
                    agent = AdPilotAgent(
                        store=store,
                        retriever=retriever,
                        settings=cfg,
                        literature=literature,
                        tracer=tracer,
                    )
                    report = agent.run(
                        query=user_query,
                        mode=mode_arg,  # type: ignore[arg-type]
                        campaign_id=cid_filter,
                        country=country_filter,
                        device=device_filter,
                        date_start=date_start_str,
                        date_end=date_end_str,
                        enable_live_arxiv=enable_live_arxiv,
                    )
                st.session_state["last_report"] = report

        report_obj: DiagnosisReport | None = st.session_state.get("last_report")
        if report_obj is not None:
            st.success(
                f"诊断完成 | Mode: `{report_obj.mode}` | Intent: `{report_obj.intent}` | "
                f"Scope: `{report_obj.scope}` | Trace: `{report_obj.trace_id}` | "
                f"Latency: `{report_obj.latency_ms:.1f} ms`"
            )
            st.markdown("#### 核心结论摘要")
            st.write(report_obj.executive_summary)
            st.caption(
                f"Verified Root Cause: `{report_obj.verified_root_cause}`（严格遵守观测不等同于已确认业务根因原则）"
            )

            if report_obj.critic_review:
                cr = report_obj.critic_review
                with st.expander(
                    f"CriticAgent 独立审校评分卡 (Approved={cr.approved}, Overall={cr.scores.get('overall', 1.0):.2f}, Revisions={cr.revision_round})",
                    expanded=False,
                ):
                    s_cols = st.columns(5)
                    for idx, (k, v) in enumerate(cr.scores.items()):
                        s_cols[idx % 5].metric(k, f"{v:.2f}")
                    st.caption(cr.critique_summary)

            col_f, col_v = st.columns(2)
            with col_f:
                st.markdown("#### 已观察到的事实 (Observed Facts)")
                for fact in report_obj.observed_facts:
                    st.markdown(f"- {fact}")
            with col_v:
                st.markdown("#### 仍需核验的信息 (Needs Verification)")
                for item in report_obj.needs_verification:
                    st.markdown(f"- {item}")

            if report_obj.hypotheses:
                st.markdown("#### 候选诊断假设（按广告漏斗环节排序）")
                for h in report_obj.hypotheses:
                    with st.expander(
                        f"#{h.priority_rank} [{h.funnel_stage.value} | confidence={h.confidence}] {h.title}",
                        expanded=(h.priority_rank <= 2),
                    ):
                        st.write(h.explanation)
                        if h.supporting_evidence:
                            st.markdown("**支持信号：** " + "；".join(h.supporting_evidence))
                        if h.needs_verification:
                            st.markdown("**待核验项：** " + "；".join(h.needs_verification))

            if report_obj.auto_research_plans:
                st.markdown("#### Auto Research 实验建议（含确定性样本量与周期估算）")
                for idx, plan in enumerate(report_obj.auto_research_plans, 1):
                    est = plan.sample_size_estimate
                    with st.expander(
                        f"实验方案 {idx}：{plan.title} [{plan.funnel_stage.value}]",
                        expanded=True,
                    ):
                        st.markdown(f"**Hypothesis**: {plan.hypothesis}")
                        st.markdown(f"**Evidence**: {'; '.join(plan.evidence)}")
                        st.markdown(f"**Experiment Design**: {plan.experiment_design}")
                        m_cols = st.columns(4)
                        m_cols[0].metric("Primary Metric", plan.primary_metric)
                        m_cols[1].metric(
                            "Sample / Arm",
                            f"{est.required_sample_per_arm:,}" if est.required_sample_per_arm else "N/A",
                        )
                        m_cols[2].metric(
                            "Estimated Days",
                            f"{est.estimated_days} d" if est.estimated_days else "N/A",
                        )
                        m_cols[3].metric("Feasible <=28d", str(est.feasible_within_28d))
                        st.info(est.feasibility_note)
                        st.markdown(f"**Guardrail Metrics**: {', '.join(plan.guardrail_metrics)}")
                        st.markdown(f"**Expected Interpretation**: {plan.expected_interpretation}")
                        st.markdown(f"**Rollback Criteria**: {plan.rollback_criteria}")
                        st.caption(plan.non_guarantee_disclaimer)

            if report_obj.literature_references:
                st.markdown("#### 自动文献调研参考 (ArXiv Literature Citations)")
                for p in report_obj.literature_references:
                    st.markdown(
                        f"- **[{p.title}]({p.url})** (`arXiv:{p.arxiv_id}`, {p.year}, `{p.source}`): {p.summary}"
                    )

            if report_obj.citations:
                st.markdown("#### 广告领域知识库引用 (RAG Citations)")
                for c in report_obj.citations:
                    st.markdown(
                        f"- **[{c.doc_id} v{c.version}] {c.title} — {c.section}** "
                        f"(score={c.score:.3f}, `{c.source_type}`): {c.snippet}"
                    )
            elif not report_obj.knowledge_available:
                st.warning(f"知识库拒答提示：{report_obj.knowledge_abstention_reason}")

            if report_obj.agent_messages:
                with st.expander("Multi-Agent 协作消息流 (Supervisor -> Analyst -> Researcher -> ExperimentDesigner -> Critic)", expanded=False):
                    msg_df = pd.DataFrame(
                        [
                            {
                                "Step": m.step,
                                "From": m.from_agent,
                                "To": m.to_agent,
                                "Stage": m.stage,
                                "Latency (ms)": m.latency_ms,
                                "Summary": m.summary,
                            }
                            for m in report_obj.agent_messages
                        ]
                    )
                    st.dataframe(msg_df, use_container_width=True)

            with st.expander("Agent 工具调用链路 Trace (Pydantic Validated)", expanded=False):
                trace_df = pd.DataFrame(
                    [
                        {
                            "Step": t.step_order,
                            "LangGraph Node": t.node_name,
                            "Tool": t.tool_name,
                            "Arguments": str(t.arguments),
                            "Success": t.success,
                            "Latency (ms)": t.latency_ms,
                            "Summary": t.summary,
                        }
                        for t in report_obj.tool_traces
                    ]
                )
                st.dataframe(trace_df, use_container_width=True)

            md_text = render_markdown_report(report_obj)
            st.download_button(
                label="导出 Markdown 诊断报告",
                data=md_text.encode("utf-8"),
                file_name=f"adpilot_report_{selected_camp}.md",
                mime="text/markdown",
            )

    # ---------------- Tab 3: RAG & Literature Explorer ----------------
    with tab_rag:
        col_kb, col_lit = st.columns(2)
        with col_kb:
            st.markdown("### 广告知识库 Hybrid RAG")
            rag_q = st.text_input(
                "输入广告领域知识问题",
                value="召回、粗排、精排、混排有什么区别？eCPM 如何计算？",
            )
            if st.button("检索知识库"):
                res = retriever.retrieve(rag_q, top_k=4)
                st.write(
                    f"Mode: `{res.retrieval_mode}` | Sufficient: `{res.has_sufficient_knowledge}` | Top Score: `{res.top_score}`"
                )
                if not res.has_sufficient_knowledge:
                    st.warning(res.abstention_reason or "Knowledge base abstained.")
                for c in res.citations:
                    with st.expander(
                        f"[{c.doc_id} v{c.version}] {c.title} — {c.section} (score={c.score:.3f})",
                        expanded=True,
                    ):
                        st.write(c.snippet)
                        st.caption(f"Source Note: {c.source_note} | BM25={c.bm25_score:.2f} | Dense={c.dense_score:.3f}")

        with col_lit:
            st.markdown("### 自动文献调研 (Verified ArXiv + Live Search)")
            lit_q = st.text_input(
                "输入广告算法/实验研究关键词",
                value="creative fatigue CTR prediction sample ratio mismatch",
            )
            if st.button("检索广告学术文献"):
                l_res = literature.search(
                    lit_q, top_k=3, enable_live_arxiv=enable_live_arxiv, language="zh"
                )
                st.write(
                    f"Mode: `{l_res.search_mode}` | Relevant: `{l_res.has_relevant_papers}`"
                )
                if not l_res.has_relevant_papers:
                    st.warning(l_res.abstention_reason or "No relevant papers found.")
                for p in l_res.papers:
                    with st.expander(
                        f"[{p.arxiv_id} | {p.year}] {p.title}",
                        expanded=True,
                    ):
                        st.write(p.summary)
                        st.markdown(f"Authors: {', '.join(p.authors)} | [ArXiv Link]({p.url}) | `{p.source}`")

    # ---------------- Tab 4: Observability & Tracing ----------------
    with tab_traces:
        st.markdown("### 可观测性与链路追踪 (Langfuse Batch API + Local JSONL)")
        st.info(
            f"Langfuse 状态：{'已配置并启用远程导出' if cfg.has_langfuse_keys else '未配置 Key，当前自动写入本地 JSONL'} | "
            f"本地轨迹文件：`{cfg.trace_log_path}`"
        )
        recent = tracer.read_recent_traces(limit=15)
        if not recent:
            st.caption("暂无轨迹记录；在 Tab 2 运行一次 Multi-Agent 诊断后即可在此查看完整 Span 链路与 Critic 评分。")
        else:
            summary_rows = [
                {
                    "Trace ID": tr["trace_id"],
                    "Timestamp": tr["started_at"],
                    "Mode": tr["mode"],
                    "Latency (ms)": tr["latency_ms"],
                    "Spans": len(tr.get("spans", [])),
                    "Critic Overall": tr.get("scores", {}).get("overall", None),
                    "Query": tr["query"][:80],
                }
                for tr in recent
            ]
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

            latest = recent[0]
            if latest.get("spans"):
                st.markdown(f"#### 最新一次 Span 明细 (`{latest['trace_id']}`)")
                sp_df = pd.DataFrame(
                    [
                        {
                            "Agent Role": s["agent_role"],
                            "Span": s["name"],
                            "Type": s["span_type"],
                            "Status": s["status"],
                            "Latency (ms)": s["latency_ms"],
                            "Output": s["output_summary"],
                        }
                        for s in latest["spans"]
                    ]
                )
                st.dataframe(sp_df, use_container_width=True)


if __name__ == "__main__":
    main()
