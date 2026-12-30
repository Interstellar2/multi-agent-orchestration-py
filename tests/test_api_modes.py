"""P2: /api/modes 端点"""
from fastapi.testclient import TestClient

from api.main import app


def test_list_modes_endpoint():
    client = TestClient(app)
    resp = client.get("/api/modes")
    assert resp.status_code == 200
    names = {m["name"] for m in resp.json()}
    assert {"intent", "semantic", "supervisor", "single_loop"} <= names
    for m in resp.json():
        assert m.get("description"), f"模式 {m['name']} 缺少描述"


def test_chat_rejects_unknown_mode():
    client = TestClient(app)
    resp = client.post("/api/chat", json={"query": "q", "mode": "no_such_mode"})
    assert resp.status_code == 400
    assert "single_loop" in resp.text
