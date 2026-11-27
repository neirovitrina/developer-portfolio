import pytest
from fastapi.testclient import TestClient
from app import app, documents

client = TestClient(app)

@pytest.fixture(autouse=True)
def reset(monkeypatch):
    documents.clear()
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    yield
    documents.clear()

def test_health():
    assert client.get("/health").json()["status"] == "ok"

def test_retrieval_and_delete():
    assert client.post("/documents", json={"id": "policy", "text": "Возврат товара возможен в течение 14 дней."}).status_code == 201
    result = client.post("/ask", json={"question": "Возврат товара"}).json()
    assert result["sources"][0]["id"] == "policy"
    assert result["mode"] == "retrieval"
    assert client.delete("/documents/policy").status_code == 200
    assert client.post("/ask", json={"question": "Возврат товара"}).json()["sources"] == []

def test_validation():
    assert client.post("/ask", json={"question": ""}).status_code == 422

def test_tenant_isolation(monkeypatch):
    monkeypatch.setenv("TENANT_KEYS", '{"alpha":"demo-a","beta":"demo-b"}')
    a = {"Authorization": "Bearer demo-a"}
    b = {"Authorization": "Bearer demo-b"}
    assert client.post("/documents", json={"id":"private","text":"unique secret"}, headers=a).status_code == 201
    assert client.post("/ask", json={"question":"unique secret"}, headers=b).json()["sources"] == []
    assert client.delete("/documents/private", headers=b).status_code == 404
    assert client.post("/ask", json={"question":"unique secret"}, headers=a).json()["sources"][0]["id"] == "private"
    assert client.post("/ask", json={"question":"unique secret"}).status_code == 401
