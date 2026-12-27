"""Optional integration tests requiring a running local Ollama instance.

Run explicitly with:
    pytest -m integration
"""

import pytest

from src.agent.planner import check_ollama_health
from src.config import get_settings


@pytest.mark.integration
def test_ollama_server_reachable():
    settings = get_settings()
    health = check_ollama_health(settings)
    assert health["online"] is True, f"Ollama is not running: {health['error']}"
