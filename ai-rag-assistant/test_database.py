import os
import uuid
import pytest
from fastapi.testclient import TestClient
import app as service
import storage

@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="Integration database not configured")
def test_pgvector_roundtrip(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    monkeypatch.setenv("TENANT_KEYS", '{"alpha":"test-a","beta":"test-b"}')
    monkeypatch.setenv("EMBEDDING_API_KEY", "mock")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(service, "embed", lambda text: [1.0] + [0.0]*1535)
    a = {"Authorization": "Bearer test-a"}
    b = {"Authorization": "Bearer test-b"}
    doc_id = uuid.uuid4().hex
    with TestClient(service.app) as client:
        try:
            assert client.post("/documents", headers=a, json={"id":doc_id,"text":"synthetic policy"}).status_code == 201
            assert storage.get_all("alpha")[doc_id] == "synthetic policy"
            assert client.post("/ask", headers=b, json={"question":"policy"}).json()["sources"] == []
            assert client.delete("/documents/"+doc_id, headers=b).status_code == 404
            assert doc_id in [s["id"] for s in client.post("/ask", headers=a, json={"question":"policy"}).json()["sources"]]
            assert client.delete("/documents/"+doc_id, headers=a).status_code == 200
            assert doc_id not in storage.get_all("alpha")
            assert doc_id not in [r[1] for r in storage.vector_search("alpha", [1.0]+[0.0]*1535)]
        finally:
            storage.delete("alpha", doc_id)
