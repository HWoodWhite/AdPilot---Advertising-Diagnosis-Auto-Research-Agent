"""FastAPI endpoint integration tests via TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from adpilot.api.app import create_app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


def test_health_and_default_summary(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["kb_chunks"] >= 10

    s = client.get("/datasets/default/summary")
    assert s.status_code == 200
    assert s.json()["quality_summary"]["valid_rows"] > 1000


def test_csv_upload_valid_and_invalid(client: TestClient) -> None:
    valid_csv = (
        "date,campaign_id,campaign_name,ad_group_id,creative_id,country,device,impressions,clicks,conversions,spend,revenue\n"
        "2026-10-01,U1,Upload_Test,AG1,CR1,US,iOS,1000,50,5,40.0,120.0\n"
    ).encode("utf-8")
    r = client.post("/datasets/upload", files={"file": ("test.csv", valid_csv, "text/csv")})
    assert r.status_code == 200
    did = r.json()["dataset_id"]

    m = client.post("/metrics/query", json={"dataset_id": did, "campaign_id": "U1"})
    assert m.status_code == 200
    assert m.json()["summary"]["clicks"] == 50

    bad_csv = b"date,campaign_id\n2026-10-01,BAD\n"
    r_bad = client.post("/datasets/upload", files={"file": ("bad.csv", bad_csv, "text/csv")})
    assert r_bad.status_code == 400


def test_diagnose_and_markdown_export(client: TestClient) -> None:
    r = client.post(
        "/diagnose",
        json={
            "dataset_id": "default",
            "query": "请诊断 CMP_002 为什么 CTR 下降？",
            "mode": "deterministic",
        },
    )
    assert r.status_code == 200
    rep = r.json()
    assert rep["verified_root_cause"] is None
    assert rep["validation_passed"] is True

    md = client.post("/reports/markdown", json=rep)
    assert md.status_code == 200
    assert "AdPilot" in md.json()["markdown"]


def test_anomalies_and_knowledge_endpoints(client: TestClient) -> None:
    a = client.post("/anomalies/detect", json={"dataset_id": "default", "campaign_id": "CMP_002"})
    assert a.status_code == 200
    assert len(a.json()["report"]["detected_anomalies"]) >= 1

    k = client.post("/knowledge/search", json={"query": "CTR 异常下降 素材疲劳", "top_k": 3})
    assert k.status_code == 200
    assert k.json()["retrieval"]["has_sufficient_knowledge"] is True

