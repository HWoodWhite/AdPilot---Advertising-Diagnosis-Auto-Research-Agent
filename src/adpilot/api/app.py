"""FastAPI REST service exposing AdPilot analytics, RAG, and LangGraph agent."""

from __future__ import annotations

from typing import Literal, Optional
import uuid
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from adpilot.agent.graph import AdPilotAgent
from adpilot.config import Settings, get_settings
from adpilot.data.store import AdDataStore
from adpilot.observability.tracer import AdPilotTracer
from adpilot.rag.retriever import AdKnowledgeRetriever
from adpilot.reporting.markdown import render_markdown_report
from adpilot.research.literature import LiteratureResearcher
from adpilot.schemas.metrics import DataQualitySummary
from adpilot.schemas.report import DiagnosisReport
from adpilot.schemas.tools import (
    DetectAnomaliesInput,
    DetectAnomaliesOutput,
    QueryCampaignMetricsInput,
    QueryCampaignMetricsOutput,
    RetrieveAdKnowledgeInput,
    RetrieveAdKnowledgeOutput,
    SearchAdLiteratureInput,
    SearchAdLiteratureOutput,
)
from adpilot.tools.registry import AdToolRegistry


class DatasetSummaryResponse(BaseModel):
    dataset_id: str
    quality_summary: DataQualitySummary
    campaigns: list[dict]


class DatasetScopedMetricsRequest(QueryCampaignMetricsInput):
    dataset_id: str = "default"


class DatasetScopedAnomalyRequest(DetectAnomaliesInput):
    dataset_id: str = "default"


class DiagnoseRequest(BaseModel):
    dataset_id: str = "default"
    query: str = Field(..., min_length=2)
    mode: Optional[Literal["deterministic", "llm"]] = None
    campaign_id: Optional[str] = None
    country: Optional[str] = None
    device: Optional[str] = None
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    enable_live_arxiv: Optional[bool] = None
    session_id: Optional[str] = None


class MarkdownExportResponse(BaseModel):
    markdown: str


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or get_settings()
    app = FastAPI(
        title="AdPilot API",
        version="0.2.0",
        description="Advertising Diagnosis & Multi-Agent Auto Research REST API (Synthetic Teaching Demo)",
    )

    retriever = AdKnowledgeRetriever(settings=cfg)
    literature = LiteratureResearcher(settings=cfg)
    tracer = AdPilotTracer(settings=cfg)
    stores: dict[str, AdDataStore] = {}

    if cfg.default_data_path.exists():
        stores["default"] = AdDataStore.from_csv_path(
            cfg.default_data_path, is_synthetic=True
        )
    if cfg.edge_data_path.exists():
        stores["edge_cases"] = AdDataStore.from_csv_path(
            cfg.edge_data_path, is_synthetic=True
        )

    def _get_store(dataset_id: str) -> AdDataStore:
        store = stores.get(dataset_id)
        if store is None:
            raise HTTPException(
                status_code=404, detail=f"Dataset '{dataset_id}' not found."
            )
        return store

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "llm_configured": cfg.has_llm_key,
            "embedding_configured": cfg.has_embedding_key,
            "langfuse_configured": cfg.has_langfuse_keys,
            "kb_chunks": len(retriever.chunks),
            "literature_catalog_size": literature.catalog_size,
            "multi_agent_roles": [
                "SupervisorRouter",
                "AnalystAgent",
                "ResearcherAgent",
                "ExperimentDesignerAgent",
                "CriticAgent",
            ],
            "loaded_datasets": list(stores.keys()),
        }

    @app.get("/datasets/default/summary", response_model=DatasetSummaryResponse)
    def default_dataset_summary() -> DatasetSummaryResponse:
        store = _get_store("default")
        return DatasetSummaryResponse(
            dataset_id="default",
            quality_summary=store.quality_summary,
            campaigns=store.list_campaigns(),
        )

    @app.get("/datasets/{dataset_id}/summary", response_model=DatasetSummaryResponse)
    def dataset_summary(dataset_id: str) -> DatasetSummaryResponse:
        store = _get_store(dataset_id)
        return DatasetSummaryResponse(
            dataset_id=dataset_id,
            quality_summary=store.quality_summary,
            campaigns=store.list_campaigns(),
        )

    @app.post("/datasets/upload", response_model=DatasetSummaryResponse)
    async def upload_dataset(file: UploadFile = File(...)) -> DatasetSummaryResponse:
        content = await file.read()
        try:
            store = AdDataStore.from_csv_bytes(
                content, source_name=file.filename or "uploaded.csv", is_synthetic=False
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV: {exc}") from exc
        dataset_id = f"upload_{uuid.uuid4().hex[:8]}"
        stores[dataset_id] = store
        return DatasetSummaryResponse(
            dataset_id=dataset_id,
            quality_summary=store.quality_summary,
            campaigns=store.list_campaigns(),
        )

    @app.post("/metrics/query", response_model=QueryCampaignMetricsOutput)
    def query_metrics(req: DatasetScopedMetricsRequest) -> QueryCampaignMetricsOutput:
        store = _get_store(req.dataset_id)
        registry = AdToolRegistry(
            store=store, retriever=retriever, literature=literature
        )
        payload = req.model_dump(exclude={"dataset_id"})
        out, _ = registry.query_campaign_metrics(payload)
        return out

    @app.post("/anomalies/detect", response_model=DetectAnomaliesOutput)
    def detect_anomalies(req: DatasetScopedAnomalyRequest) -> DetectAnomaliesOutput:
        store = _get_store(req.dataset_id)
        registry = AdToolRegistry(
            store=store, retriever=retriever, literature=literature
        )
        payload = req.model_dump(exclude={"dataset_id"})
        out, _ = registry.detect_anomalies(payload)
        return out

    @app.post("/knowledge/search", response_model=RetrieveAdKnowledgeOutput)
    def search_knowledge(req: RetrieveAdKnowledgeInput) -> RetrieveAdKnowledgeOutput:
        default_store = stores.get("default")
        if default_store is None:
            res = retriever.retrieve(query=req.query, top_k=req.top_k)
            return RetrieveAdKnowledgeOutput(retrieval=res)
        registry = AdToolRegistry(
            store=default_store, retriever=retriever, literature=literature
        )
        out, _ = registry.retrieve_ad_knowledge(req.model_dump())
        return out

    @app.post("/literature/search", response_model=SearchAdLiteratureOutput)
    def search_literature(req: SearchAdLiteratureInput) -> SearchAdLiteratureOutput:
        default_store = stores.get("default")
        if default_store is None:
            res = literature.search(
                query=req.query,
                funnel_stages=req.funnel_stages,
                top_k=req.top_k,
                enable_live_arxiv=req.enable_live_arxiv,
                language=req.language,
            )
            return SearchAdLiteratureOutput(result=res)
        registry = AdToolRegistry(
            store=default_store, retriever=retriever, literature=literature
        )
        out, _ = registry.search_ad_literature(req.model_dump())
        return out

    @app.get("/traces/recent")
    def recent_traces(limit: int = 20) -> dict:
        traces = tracer.read_recent_traces(limit=max(1, min(100, limit)))
        return {
            "langfuse_configured": cfg.has_langfuse_keys,
            "local_trace_log_enabled": cfg.enable_local_trace_log,
            "count": len(traces),
            "traces": traces,
        }

    @app.post("/diagnose", response_model=DiagnosisReport)
    def diagnose(req: DiagnoseRequest) -> DiagnosisReport:
        store = _get_store(req.dataset_id)
        agent = AdPilotAgent(
            store=store,
            retriever=retriever,
            settings=cfg,
            literature=literature,
            tracer=tracer,
        )
        return agent.run(
            query=req.query,
            mode=req.mode,
            campaign_id=req.campaign_id,
            country=req.country,
            device=req.device,
            date_start=req.date_start,
            date_end=req.date_end,
            enable_live_arxiv=req.enable_live_arxiv,
            session_id=req.session_id,
        )

    @app.post("/reports/markdown", response_model=MarkdownExportResponse)
    def export_markdown(report: DiagnosisReport) -> MarkdownExportResponse:
        return MarkdownExportResponse(markdown=render_markdown_report(report))

    return app


app = create_app()
