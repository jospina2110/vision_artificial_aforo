from config import Settings


def test_settings_defaults_for_gemini_and_firestore(monkeypatch):
    for name in ("FIRESTORE_DATABASE", "GEMINI_MODEL", "VERTEX_LOCATION"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)
    assert settings.firestore_database == "(default)"
    assert settings.gemini_model == "gemini-3.5-flash"
    assert settings.vertex_location == "global"


def test_firestore_database_can_be_overridden():
    settings = Settings(_env_file=None, firestore_database="db0jorge")
    assert settings.firestore_database == "db0jorge"
