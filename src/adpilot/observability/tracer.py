"""Observability and tracing module (Langfuse Batch Ingestion API + local JSONL fallback)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterator, Optional
import uuid
import time
import httpx

from adpilot.config import Settings, get_settings
from adpilot.schemas.report import TraceSpan


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ActiveTrace:
    """In-flight trace accumulator collecting hierarchical spans and evaluation scores."""

    def __init__(
        self,
        query: str,
        mode: str,
        session_id: Optional[str] = None,
    ) -> None:
        self.trace_id = f"tr_{uuid.uuid4().hex[:16]}"
        self.session_id = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        self.query = query
        self.mode = mode
        self.started_at = _utc_iso()
        self.started_perf = time.perf_counter()
        self.spans: list[TraceSpan] = []
        self.scores: dict[str, float] = {}

    @contextmanager
    def span(
        self,
        name: str,
        span_type: str = "agent",
        agent_role: str = "Supervisor",
        input_summary: str = "",
        parent_span_id: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> Iterator[dict]:
        span_id = f"sp_{uuid.uuid4().hex[:12]}"
        t0 = time.perf_counter()
        start_ts = _utc_iso()
        ctx_bag = {"output_summary": "", "metadata": dict(metadata or {})}
        status = "ok"
        try:
            yield ctx_bag
        except Exception as exc:
            status = "error"
            ctx_bag["output_summary"] = f"Error: {exc}"
            raise
        finally:
            end_ts = _utc_iso()
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            self.spans.append(
                TraceSpan(
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    name=name,
                    span_type=span_type,  # type: ignore[arg-type]
                    agent_role=agent_role,
                    status=status,  # type: ignore[arg-type]
                    started_at=start_ts,
                    ended_at=end_ts,
                    latency_ms=elapsed,
                    input_summary=input_summary[:240],
                    output_summary=str(ctx_bag.get("output_summary", ""))[:240],
                    metadata=ctx_bag.get("metadata", {}),
                )
            )


class AdPilotTracer:
    """Exports completed traces to local JSONL and optionally Langfuse Ingestion API."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def start_trace(
        self,
        query: str,
        mode: str,
        session_id: Optional[str] = None,
    ) -> ActiveTrace:
        return ActiveTrace(query=query, mode=mode, session_id=session_id)

    def finalize_and_export(
        self,
        trace: ActiveTrace,
        output_summary: str,
        metadata: Optional[dict] = None,
    ) -> tuple[bool, Optional[str]]:
        ended_at = _utc_iso()
        total_ms = round((time.perf_counter() - trace.started_perf) * 1000.0, 2)
        record = {
            "trace_id": trace.trace_id,
            "session_id": trace.session_id,
            "query": trace.query,
            "mode": trace.mode,
            "started_at": trace.started_at,
            "ended_at": ended_at,
            "latency_ms": total_ms,
            "output_summary": output_summary[:400],
            "scores": trace.scores,
            "metadata": metadata or {},
            "spans": [s.model_dump() for s in trace.spans],
        }

        if self.settings.enable_local_trace_log:
            try:
                log_path = Path(self.settings.trace_log_path)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception:
                pass

        if not self.settings.has_langfuse_keys:
            return False, None

        return self._export_to_langfuse(record)

    def _export_to_langfuse(self, record: dict) -> tuple[bool, Optional[str]]:
        batch: list[dict] = [
            {
                "id": f"ev_{uuid.uuid4().hex[:12]}",
                "type": "trace-create",
                "timestamp": record["started_at"],
                "body": {
                    "id": record["trace_id"],
                    "name": "adpilot-multi-agent-diagnosis",
                    "sessionId": record["session_id"],
                    "input": {"query": record["query"], "mode": record["mode"]},
                    "output": {"summary": record["output_summary"]},
                    "metadata": record["metadata"],
                    "tags": ["adpilot", record["mode"]],
                },
            }
        ]

        for sp in record["spans"]:
            batch.append(
                {
                    "id": f"ev_{uuid.uuid4().hex[:12]}",
                    "type": "span-create",
                    "timestamp": sp["started_at"],
                    "body": {
                        "id": sp["span_id"],
                        "traceId": record["trace_id"],
                        "parentObservationId": sp.get("parent_span_id"),
                        "name": sp["name"],
                        "startTime": sp["started_at"],
                        "endTime": sp["ended_at"],
                        "input": sp["input_summary"],
                        "output": sp["output_summary"],
                        "metadata": {
                            "agent_role": sp["agent_role"],
                            "span_type": sp["span_type"],
                            **sp.get("metadata", {}),
                        },
                        "level": "ERROR" if sp["status"] == "error" else "DEFAULT",
                    },
                }
            )

        for score_name, score_val in record.get("scores", {}).items():
            batch.append(
                {
                    "id": f"ev_{uuid.uuid4().hex[:12]}",
                    "type": "score-create",
                    "timestamp": record["ended_at"],
                    "body": {
                        "id": f"sc_{uuid.uuid4().hex[:12]}",
                        "traceId": record["trace_id"],
                        "name": score_name,
                        "value": float(score_val),
                    },
                }
            )

        endpoint = self.settings.langfuse_host.rstrip("/") + "/api/public/ingestion"
        try:
            resp = httpx.post(
                endpoint,
                json={"batch": batch},
                auth=(
                    self.settings.langfuse_public_key,
                    self.settings.langfuse_secret_key,
                ),
                timeout=5.0,
            )
            if 200 <= resp.status_code < 300:
                return True, None
            return False, f"Langfuse HTTP {resp.status_code}"
        except Exception as exc:
            return False, str(exc)

    def read_recent_traces(self, limit: int = 20) -> list[dict]:
        log_path = Path(self.settings.trace_log_path)
        if not log_path.exists():
            return []
        lines = [
            ln.strip()
            for ln in log_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        recent = lines[-limit:]
        out: list[dict] = []
        for ln in reversed(recent):
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
        return out
