from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from sqlagent.db import Database
from sqlagent.seed import seed_database


@pytest.fixture(autouse=True)
def _no_api_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tests must never depend on, or reach, the real API, whatever the shell has set.
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def seeded_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("data") / "shop.db"
    seed_database(path)
    return path


@pytest.fixture
def db(seeded_db: Path) -> Iterator[Database]:
    with Database(seeded_db, max_rows=50, timeout_s=2.0) as database:
        yield database
