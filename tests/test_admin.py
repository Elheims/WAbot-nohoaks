"""ADMIN_TOKEN guards the console API, uploads and /metrics; public pages stay open."""
import dataclasses

import pytest
from fastapi.testclient import TestClient

from antihoax import config
from antihoax.app import app

ADMIN_PATHS = [
    "/api/meta",
    "/api/overview",
    "/api/checks",
    "/api/web-checks/1",
    "/api/channel-queue",
    "/api/uploads/abc.jpg",
    "/metrics",
]


@pytest.fixture
def locked(monkeypatch):
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, admin_token="tok-123456789"))


@pytest.mark.parametrize("path", ADMIN_PATHS)
def test_admin_paths_need_the_token(locked, path):
    with TestClient(app) as client:
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"X-Admin-Token": "wrong"}).status_code == 401


def test_admin_writes_need_the_token(locked):
    with TestClient(app) as client:
        assert client.post("/api/ingest").status_code == 401
        assert client.post("/api/cache/clear").status_code == 401
        assert client.post("/api/channel-queue/1", json={"status": "published"}).status_code == 401


def test_right_token_is_accepted_in_either_header(locked):
    with TestClient(app) as client:
        assert client.get("/api/overview", headers={"X-Admin-Token": "tok-123456789"}).status_code == 200
        assert client.get("/metrics", headers={"Authorization": "Bearer tok-123456789"}).status_code == 200


def test_public_pages_stay_open(locked):
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/cek").status_code == 200
        assert client.get("/api/public/meta").status_code == 200
        assert client.get("/healthz").status_code == 200
