from config import Settings
from services.store_service import FirestoreStore


class _DummyClient:
    def collection(self, name):
        return object()


def test_firestore_store_uses_configured_database(monkeypatch):
    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return _DummyClient()

    monkeypatch.setattr("services.store_service.firestore.Client", fake_client)
    FirestoreStore(Settings(_env_file=None, project_id="demo", firestore_database="db0jorge"))

    assert captured == {"project": "demo", "database": "db0jorge"}
