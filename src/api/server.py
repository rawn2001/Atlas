"""Point d'entrée uvicorn : `PYTHONPATH=src uvicorn api.server:app --host 0.0.0.0 --port 8000`."""

from agents.platform import KnowledgePlatform
from core.config import load_settings

from .app import create_app

_settings = load_settings()
app = create_app(KnowledgePlatform.open(_settings), _settings.get("api", "database_url"),
                 _settings.path(_settings.get("api", "storage_dir", "artifacts/storage")))
