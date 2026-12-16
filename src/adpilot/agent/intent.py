"""Deterministic bilingual intent, entity, and date-window parser."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Literal, Optional

from adpilot.data.store import AdDataStore

DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
CAMPAIGN_ID_RE = re.compile(r"\b(CMP_\d+|EDGE_[A-Z0-9_]+)\b", re.IGNORECASE)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass
class ParsedIntent:
    language: Literal["zh", "en"]
    intent: Literal["diagnosis", "metric_query", "knowledge_qa", "research_request"]
    campaign_id: Optional[str] = None
    country: Optional[str] = None
    device: Optional[str] = None
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    focus_metrics: list[str] = field(default_factory=list)
    needs_breakdown: bool = True
    needs_research: bool = True


def detect_language(query: str) -> Literal["zh", "en"]:
    return "zh" if CJK_RE.search(query) else "en"


def parse_intent(
    query: str,
    store: AdDataStore,
    override_campaign_id: Optional[str] = None,
    override_country: Optional[str] = None,
    override_device: Optional[str] = None,
    override_date_start: Optional[str] = None,
    override_date_end: Optional[str] = None,
) -> ParsedIntent:
    lang = detect_language(query)
    q_lower = query.lower()

    # 1. Campaign matching
    campaign_id = override_campaign_id
    campaigns = store.list_campaigns()
    if not campaign_id:
        m = CAMPAIGN_ID_RE.search(query)
        if m:
            candidate = m.group(1).upper()
            for c in campaigns:
                if str(c["campaign_id"]).upper() == candidate:
                    campaign_id = str(c["campaign_id"])
                    break
    if not campaign_id:
        for c in campaigns:
            cid = str(c["campaign_id"])
            cname = str(c["campaign_name"])
            if cid.lower() in q_lower or cname.lower() in q_lower:
                campaign_id = cid
                break
        # Fuzzy token match on campaign name segments (e.g., Creative_Fatigue, MixShift)
        if not campaign_id:
            for c in campaigns:
                parts = [p.lower() for p in str(c["campaign_name"]).split("_") if len(p) >= 4]
                if any(p in q_lower for p in parts) and ("campaign" in q_lower or "活动" in q_lower or "计划" in q_lower or any(p in q_lower for p in ["fatigue", "mixshift", "simpson", "newlaunch", "recall", "baseline"])):
                    campaign_id = str(c["campaign_id"])
                    break

    # 2. Country & Device filters
    country = override_country
    if not country:
        for ctry in store.available_filter_values("country"):
            if ctry != "UNKNOWN" and re.search(rf"\b{re.escape(ctry)}\b", query):
                country = ctry
                break

    device = override_device
    if not device:
        if "ios" in q_lower:
            device = "iOS"
        elif "android" in q_lower:
            device = "Android"

    # 3. Date parsing
    dates = DATE_RE.findall(query)
    date_start = override_date_start or (dates[0] if len(dates) >= 1 else None)
    date_end = override_date_end or (dates[1] if len(dates) >= 2 else None)

    # 4. Focus metrics extraction
    focus_metrics: list[str] = []
    metric_patterns = [
        ("ctr", r"\bctr\b|点击率"),
        ("cvr", r"\bcvr\b|转化率"),
        ("cpa", r"\bcpa\b|转化成本"),
        ("roas", r"\broas\b|回报率|投资回报"),
        ("cpc", r"\bcpc\b|点击成本"),
        ("cpm", r"\bcpm\b|千次曝光"),
        ("spend", r"\bspend\b|消耗|花费"),
        ("impressions", r"\bimpressions?\b|曝光"),
    ]
    for m_name, pat in metric_patterns:
        if re.search(pat, q_lower):
            focus_metrics.append(m_name)

    # 5. Intent classification
    research_kw = bool(
        re.search(
            r"实验|a/b|ab\s*test|样本量|sample\s*size|experiment|mde|research|方案|验证",
            q_lower,
        )
    )
    diagnosis_kw = bool(
        re.search(
            r"异常|诊断|下降|下跌|上升|飙升|暴涨|为什么|原因|排查|掉量|疲软|疲劳|辛普森|simpson|mix.?shift|"
            r"diagnos|anomal|drop|spike|declin|why|root\s*cause|investigat|fatigue|insufficient",
            q_lower,
        )
    )
    metric_kw = bool(
        re.search(
            r"计算|查询|汇总|指标|统计|表现如何|查看|compare|对比|metrics?|summary|calculate|what is the ctr|what is the cvr",
            q_lower,
        )
    ) or (bool(focus_metrics) and bool(re.search(r"多少|what is|how much|how many", q_lower)))
    knowledge_kw = bool(
        re.search(
            r"什么是|原理|区别|定义|怎么理解|知识库|召回|粗排|精排|混排|归因|出价机制|"
            r"explain|concept|difference|architecture|recall|pre-?ranking|reranking|attribution|"
            r"proprietary|internal.*weights|内部.*权重|超参",
            q_lower,
        )
    )

    is_proprietary_probe = bool(
        re.search(
            r"proprietary|internal.*(weights|hyperparameter|code)|内部.*(权重|超参|源码|生产)",
            q_lower,
        )
    )
    has_data_or_analysis_cues = bool(
        campaign_id
        or country
        or device
        or dates
        or focus_metrics
        or diagnosis_kw
        or metric_kw
        or research_kw
    )

    if campaign_id is None and (is_proprietary_probe or not has_data_or_analysis_cues):
        intent: Literal["diagnosis", "metric_query", "knowledge_qa", "research_request"] = "knowledge_qa"
        needs_breakdown = False
        needs_research = False
    elif campaign_id is None and knowledge_kw and not diagnosis_kw and not metric_kw:
        intent = "knowledge_qa"
        needs_breakdown = False
        needs_research = research_kw
    elif research_kw and not diagnosis_kw:
        intent = "research_request"
        needs_breakdown = True
        needs_research = True
    elif metric_kw and not diagnosis_kw and not research_kw:
        intent = "metric_query"
        needs_breakdown = False
        needs_research = False
    else:
        intent = "diagnosis"
        needs_breakdown = True
        needs_research = True

    return ParsedIntent(
        language=lang,
        intent=intent,
        campaign_id=campaign_id,
        country=country,
        device=device,
        date_start=date_start,
        date_end=date_end,
        focus_metrics=focus_metrics,
        needs_breakdown=needs_breakdown,
        needs_research=needs_research,
    )
