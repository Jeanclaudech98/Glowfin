"""End-to-end tests for the repo management endpoints (add, list, get, delete)."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import httpx
import pytest

from glowfin.api import repos
from glowfin.server import create_app
from glowfin.storage.metadata import RepoStatus
from glowfin.storage.pipeline import _repo_lock
from tests.e2e.conftest import (
    FakeEncoder,
    collect_sse,
    make_state,
    wait_until_indexed,
    write_demo_repo,
)


def client_for(app: object) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost")


async def test_add_list_get_repo(tmp_path: Path) -> None:
    state = make_state(tmp_path, "unused")
    repo_path = write_demo_repo(tmp_path)
    async with client_for(create_app(state=state)) as client:
        added = await client.post("/api/repos", json={"path": str(repo_path), "name": "demo"})
        assert added.status_code == 201
        repo_id = added.json()["id"]
        assert (await wait_until_indexed(client, repo_id))["stage"] == "done"

        listed = await client.get("/api/repos")
        assert listed.status_code == 200
        assert any(r["id"] == repo_id for r in listed.json())

        got = await client.get(f"/api/repos/{repo_id}")
        assert got.status_code == 200
        assert got.json()["name"] == "demo"


async def test_add_repo_requires_path_or_url(tmp_path: Path) -> None:
    state = make_state(tmp_path, "unused")
    async with client_for(create_app(state=state)) as client:
        resp = await client.post("/api/repos", json={"name": "demo"})
    assert resp.status_code == 422


async def test_delete_repo_returns_empty_204(tmp_path: Path) -> None:
    """Regression test: the route must register without the FastAPI 204-body assertion
    failing, and must actually respond with an empty body."""
    state = make_state(tmp_path, "unused")
    repo_path = write_demo_repo(tmp_path)
    async with client_for(create_app(state=state)) as client:
        added = await client.post("/api/repos", json={"path": str(repo_path), "name": "demo"})
        repo_id = added.json()["id"]
        await wait_until_indexed(client, repo_id)

        deleted = await client.delete(f"/api/repos/{repo_id}")
        assert deleted.status_code == 204
        assert deleted.content == b""

        missing = await client.get(f"/api/repos/{repo_id}")
        assert missing.status_code == 404


async def test_delete_unknown_repo_404(tmp_path: Path) -> None:
    state = make_state(tmp_path, "unused")
    async with client_for(create_app(state=state)) as client:
        resp = await client.delete("/api/repos/nope")
    assert resp.status_code == 404


async def test_get_unknown_repo_404(tmp_path: Path) -> None:
    state = make_state(tmp_path, "unused")
    async with client_for(create_app(state=state)) as client:
        resp = await client.get("/api/repos/nope")
    assert resp.status_code == 404


async def test_a_repo_being_embedded_is_ready_and_can_be_removed(tmp_path: Path) -> None:
    class SlowEncoder(FakeEncoder):
        """Holds the first batch until released, so the test sees the run mid-embedding."""

        def __init__(self) -> None:
            self.started, self.release = threading.Event(), threading.Event()

        def encode(self, sentences: list[str], **kwargs: object) -> object:
            self.started.set()
            self.release.wait(10)
            return super().encode(sentences, **kwargs)

    state = make_state(tmp_path, "unused")
    encoder = SlowEncoder()
    state.pipeline.embedder._model = encoder
    repo_path = write_demo_repo(tmp_path)
    async with client_for(create_app(state=state)) as client:
        added = await client.post("/api/repos", json={"path": str(repo_path), "name": "demo"})
        repo_id = added.json()["id"]
        assert await asyncio.to_thread(encoder.started.wait, 10)

        repo = (await client.get(f"/api/repos/{repo_id}")).json()
        assert repo["status"] == "ready" and repo["vectors_pending"] > 0
        assert repo["progress"]["stage"] in ("ready", "embed")
        again = await client.post(f"/api/repos/{repo_id}/reindex")
        assert again.status_code == 409

        removing = asyncio.create_task(client.delete(f"/api/repos/{repo_id}"))
        await asyncio.sleep(0.05)
        encoder.release.set()
        assert (await removing).status_code == 204
        assert (await client.get(f"/api/repos/{repo_id}")).status_code == 404
        assert repo_id not in state.index_jobs


@pytest.mark.parametrize("status", ["pending", "indexing"])
async def test_a_run_that_crashed_can_be_followed_and_started_again(
    tmp_path: Path, status: RepoStatus
) -> None:
    """The status a killed server leaves behind, with nothing indexing the repository."""
    state = make_state(tmp_path, "unused")
    repo_path = write_demo_repo(tmp_path)
    state.metadata.upsert_repo("crashed", "demo", str(repo_path), status=status)
    async with client_for(create_app(state=state)) as client:
        url = "/api/repos/crashed"
        events = await asyncio.wait_for(collect_sse(client, "GET", f"{url}/index"), 10)
        assert [name for name, _ in events] == ["error"]
        assert "interrupted" in events[0][1]["message"]

        state.metadata.update_status("crashed", status)
        again = await client.post(f"{url}/reindex")
        assert again.status_code == 202
        assert (await wait_until_indexed(client, "crashed"))["stage"] == "done"
        assert (await client.get(url)).json()["status"] == "ready"


async def test_a_crashed_run_is_shown_as_interrupted(tmp_path: Path) -> None:
    """The web app offers "Index again" only for a repository that isn't being indexed."""
    state = make_state(tmp_path, "unused")
    source = str(write_demo_repo(tmp_path))
    async with client_for(create_app(state=state)) as client:
        state.metadata.upsert_repo("crashed", "demo", source, status="indexing")
        listed = (await client.get("/api/repos")).json()[0]
        assert listed["status"] == "error" and "interrupted" in listed["error"]
        state.metadata.update_status("crashed", "indexing")
        assert (await client.get("/api/repos/crashed")).json()["status"] == "error"


async def test_a_run_in_another_process_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(repos, "_POLL_SECONDS", 0.01)
    state = make_state(tmp_path, "unused")
    source = str(write_demo_repo(tmp_path))
    state.metadata.upsert_repo("busy", "demo", source, status="indexing")
    async with client_for(create_app(state=state)) as client:
        with _repo_lock(state.data_dir, "busy", "demo"):  # as `glowfin index` holds it
            assert (await client.get("/api/repos")).json()[0]["status"] == "indexing"
            assert (await client.post("/api/repos/busy/reindex")).status_code == 409
            following = asyncio.create_task(collect_sse(client, "GET", "/api/repos/busy/index"))
            await asyncio.sleep(0.1)
            assert not following.done()
            state.metadata.update_status("busy", "ready")
        events = await asyncio.wait_for(following, 10)
        assert [name for name, _ in events] == ["done"]


def test_a_run_that_just_ended_is_not_marked_interrupted(tmp_path: Path) -> None:
    state = make_state(tmp_path, "unused")
    before = state.metadata.upsert_repo("demo", "demo", str(tmp_path), status="indexing")
    state.metadata.update_status("demo", "ready")  # it ended after `before` was read
    assert state.pipeline.mark_if_interrupted(before).status == "ready"


async def test_every_client_gets_all_the_events_of_a_run(tmp_path: Path) -> None:
    release, started = threading.Event(), threading.Event()

    class SlowEncoder(FakeEncoder):
        def encode(self, sentences: list[str], **kwargs: object) -> object:
            started.set()
            release.wait(10)
            return super().encode(sentences, **kwargs)

    state = make_state(tmp_path, "unused")
    state.pipeline.embedder._model = SlowEncoder()
    repo_path = write_demo_repo(tmp_path)
    async with client_for(create_app(state=state)) as client:
        added = await client.post("/api/repos", json={"path": str(repo_path), "name": "demo"})
        url = f"/api/repos/{added.json()['id']}/index"
        first = asyncio.create_task(collect_sse(client, "GET", url))
        assert await asyncio.to_thread(started.wait, 10)
        second = asyncio.create_task(collect_sse(client, "GET", url))  # joins mid-run
        await asyncio.sleep(0.1)
        release.set()
        one, two = await asyncio.wait_for(asyncio.gather(first, second), 20)
    assert one == two
    stages = [data["stage"] for _, data in one]
    assert stages[0] == "scan" and stages[-1] == "done" and stages.count("done") == 1
