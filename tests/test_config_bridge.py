import importlib


def test_config_bridge_exports_match():
    app_cfg = importlib.import_module("app.core.config")
    compat = importlib.import_module("config.settings")

    # Values that should be bridged 1:1
    assert compat.OPENAI_API_KEY == app_cfg.settings.OPENAI_API_KEY
    assert compat.QDRANT_URL == app_cfg.settings.QDRANT_URL
    assert compat.QDRANT_API_KEY == app_cfg.settings.QDRANT_API_KEY
    assert compat.CHILDREN_COLLECTION == app_cfg.settings.CHILDREN_COLLECTION
    assert compat.PARENTS_COLLECTION == app_cfg.settings.PARENTS_COLLECTION
    assert compat.DISEASES_COLLECTION == app_cfg.settings.DISEASES_COLLECTION
    assert compat.EMBEDDING_MODEL == app_cfg.settings.EMBEDDING_MODEL
