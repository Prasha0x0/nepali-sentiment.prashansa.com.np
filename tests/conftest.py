from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def generated_film_states():
    if not Path("site/public/data/states.bin").exists():
        from sentiment.export import generate

        generate(states_only=True)
