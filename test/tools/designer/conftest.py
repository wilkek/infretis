"""Designer tests write runs in tmp folders: their run.sh uses the live checkout, so that the tests do not
make frozen code copies (codepin) next to the developer's checkout. test_codepin_* test the copies."""
import pytest


@pytest.fixture(autouse=True)
def _live_run_code(monkeypatch):
    monkeypatch.setenv("INFRETISSIMO_RUN_CODE", "live")
