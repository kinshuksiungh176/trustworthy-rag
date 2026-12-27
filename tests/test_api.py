from fastapi.testclient import TestClient

import api


def test_health():
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
