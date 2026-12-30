"""CRD_TOP_K_FILES was parsed, documented, and then dropped on the floor.

`config.py` maps the env var onto `Settings.top_k_files` and `.env.example` advertises it,
but `/review` built its `ReviewRequest` straight from JSON, where `top_k` defaulted to a
literal 5 inside the model. Nothing on the serving path read `settings.top_k_files`, so the
documented deployment knob changed nothing: on a 14-module index with a 6-file diff, every
setting from 1 to 99 served the same 5 proposals, and the cap a reviewer's false-positive
budget is sized against was never the cap the operator configured.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from crdefects.config import Settings
from crdefects.serve import create_app

MODULES = ["cart", "billing", "queue", "session", "invoice", "refund", "ledger", "router",
           "parser", "socket", "cache", "token", "policy", "audit"]


def _hunk(name: str) -> str:
    return (f"--- a/src/{name}.py\n+++ b/src/{name}.py\n@@ -1,3 +1,3 @@\n"
            f" def handle_{name}(obj, value):\n-    obj.state = value\n"
            f"+    obj.state = abs(value) if value else None\n    return obj\n")


#: A diff that touches six modules, so the retriever has more candidates than any cap here.
DIFF = "".join(_hunk(name) for name in MODULES[:6])


def _client(where: Path, settings: Settings) -> TestClient:
    repo = where / "repo"
    (repo / "src").mkdir(parents=True)
    for name in MODULES:
        (repo / "src" / f"{name}.py").write_text(
            f"def handle_{name}(obj, value):\n    obj.state = value\n    return obj\n",
            encoding="utf-8")
    return TestClient(create_app(index_root=str(repo), settings=settings))


def _served(where: Path, settings: Settings, body: dict | None = None) -> list[dict]:
    response = _client(where, settings).post(
        "/review", json={"repo": "demo", "diff": DIFF, **(body or {})})
    assert response.status_code == 200, response.text
    return response.json()


def test_the_configured_cap_limits_the_served_proposals(tmp_path):
    """Without a cap in the request, CRD_TOP_K_FILES is the number the reviewer gets."""
    assert len(_served(tmp_path / "all", Settings(top_k_files=99))) == len(MODULES)
    for cap in (1, 2, 3):
        served = _served(tmp_path / f"cap{cap}", Settings(top_k_files=cap))
        assert len(served) == cap, f"CRD_TOP_K_FILES={cap} served {len(served)} proposals"


def test_the_documented_env_var_reaches_the_served_number(tmp_path):
    settings = Settings.from_env({"CRD_TOP_K_FILES": "2"})
    assert settings.top_k_files == 2
    assert len(_served(tmp_path / "env", settings)) == 2


def test_the_default_stays_five_for_deployments_that_set_nothing(tmp_path):
    assert len(_served(tmp_path / "default", Settings())) == 5


def test_an_explicit_request_still_overrides_the_deployment_default(tmp_path):
    served = _served(tmp_path / "override", Settings(top_k_files=1), {"top_k": 3})
    assert len(served) == 3


def test_health_reports_the_cap_the_deployment_is_running(tmp_path):
    payload = _client(tmp_path / "health", Settings(top_k_files=2)).get("/healthz").json()
    assert payload["top_k_files"] == 2
