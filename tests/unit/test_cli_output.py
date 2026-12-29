"""Output folders and drift baselines are checked before a command does any work."""

from __future__ import annotations

import importlib
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from glowfin import cli, feedback
from glowfin.api import engine
from glowfin.cli import _common, answers
from glowfin.drift.findings import DriftFinding
from glowfin.drift.reporter import DriftReporter
from glowfin.explore import diagrams, issues, tours

# By module name: the package may also expose commands called the same as their modules.
drift_cli = importlib.import_module("glowfin.cli.drift")
explore_cli = importlib.import_module("glowfin.cli.explore")

# Each command, with the option and file name it saves to.
COMMANDS = [
    pytest.param(["drift", "--no-llm"], "--out", "report.json", id="drift"),
    pytest.param(["diagram"], "--out", "map.md", id="diagram"),
    pytest.param(["tour", "routing"], "--out", "flow.tour", id="tour"),
    pytest.param(["issue", "It crashes at start"], "--out", "issue.md", id="issue"),
    pytest.param(["guide"], "--out", "guide.md", id="guide"),
    pytest.param(["eval"], "--export", "suite.json", id="eval"),
]


@pytest.fixture
def work(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Replace what the commands run; ``calls`` lists the work started, and ``folders`` are
    the ones that must exist by then."""
    seen = SimpleNamespace(calls=[], folders=[], reporter=DriftReporter([]))
    record = SimpleNamespace(id="demo-id", name="demo", source=str(tmp_path), head_sha="")

    def start(name: str) -> None:
        seen.calls.append(name)
        missing = [folder for folder in seen.folders if not folder.is_dir()]
        assert not missing, f"{name} started before {missing} existed"

    def get_state(self: Any) -> SimpleNamespace:
        start("engine")
        return SimpleNamespace(metadata=object())

    def resolve_repo(*args: Any, **kwargs: Any) -> SimpleNamespace:
        start("resolve_repo")
        return record

    monkeypatch.setattr(answers._Engine, "get", get_state)
    monkeypatch.setattr(_common, "resolve_repo", resolve_repo)
    monkeypatch.setattr(answers, "_check_ready", lambda repo: None)
    monkeypatch.setattr(explore_cli, "_check_ready", lambda repo: None)

    async def drift_report(*args: Any, **kwargs: Any) -> tuple[DriftReporter, Path]:
        start("drift")
        return seen.reporter, tmp_path

    settings = SimpleNamespace(min_confidence="medium", fail_on="high", ci_mode=False)
    monkeypatch.setattr(drift_cli, "_drift_report", drift_report)
    monkeypatch.setattr(drift_cli, "_drift_settings", lambda: settings)

    symbols = tmp_path / "symbols.db"
    symbols.touch()
    drawing = SimpleNamespace(title="Modules", notes=[], to_mermaid=lambda link: "flowchart TD\n")
    config = SimpleNamespace(data_dir=tmp_path)
    monkeypatch.setattr("glowfin.config.get_config", lambda: config)
    monkeypatch.setattr("glowfin.storage.paths.symbols_db_path", lambda *args: symbols)
    monkeypatch.setattr(
        "glowfin.storage.symbols.SymbolStore",
        lambda *args: SimpleNamespace(load=lambda: None),
    )
    monkeypatch.setattr(
        "glowfin.retrieval.repomap.RepoMap", SimpleNamespace(load=lambda path: None)
    )
    monkeypatch.setattr(diagrams, "module_map", lambda *args, **kwargs: drawing)
    monkeypatch.setattr(explore_cli, "_permalinks", lambda repo: None)

    async def tour_events(*args: Any, **kwargs: Any) -> AsyncIterator[dict[str, str]]:
        yield engine.sse("tour", {"codetour": {"title": "routing"}, "markdown": "# Tour\n"})

    monkeypatch.setattr(tours, "tour_events", tour_events)

    async def locate(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(issues, "locate", locate)
    monkeypatch.setattr(issues, "issue_payload", lambda *args: {})
    monkeypatch.setattr(issues, "issue_markdown", lambda data: "# Issue\n")

    async def answer_events(*args: Any) -> AsyncIterator[dict[str, str]]:
        yield engine.sse("token", {"text": "Verified section."})

    monkeypatch.setattr(engine, "answer_events", answer_events)

    async def replay(*args: Any) -> list[Any]:
        return []

    monkeypatch.setattr(feedback, "rated_answers", lambda *args: [])
    monkeypatch.setattr(feedback, "replay", replay)
    monkeypatch.setattr(feedback, "summary", lambda *args: {"replayed": 0})
    monkeypatch.setattr(feedback, "suite", lambda *args: {"questions": []})
    return seen


def _run(*args: str) -> Any:
    return CliRunner().invoke(cli.app, list(args))


def _assert_clean_failure(result: Any, work: SimpleNamespace) -> None:
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit)  # a message, not a traceback
    assert result.stdout == ""
    assert work.calls == []


@pytest.mark.parametrize(("command", "option", "name"), COMMANDS)
def test_missing_parents_are_created_before_the_work(
    work: SimpleNamespace, tmp_path: Path, command: list[str], option: str, name: str
) -> None:
    out = tmp_path / "new" / "nested" / name
    work.folders.append(out.parent)

    result = _run(*command, option, str(out))

    assert result.exit_code == 0, result.output
    assert work.calls
    assert out.read_text(encoding="utf-8")
    assert "Wrote" in result.stderr


@pytest.mark.parametrize("folder", ["blocked", "blocked/nested"])
@pytest.mark.parametrize(("command", "option", "name"), COMMANDS)
def test_a_file_in_place_of_a_parent_stops_before_the_work(
    work: SimpleNamespace,
    tmp_path: Path,
    command: list[str],
    option: str,
    name: str,
    folder: str,
) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("keep me", encoding="utf-8")

    result = _run(*command, option, str(tmp_path / folder / name))

    _assert_clean_failure(result, work)
    assert "Can't write" in result.stderr
    assert len(result.stderr.splitlines()) == 1
    assert "is a file, not a folder" in result.stderr
    assert blocked.read_text(encoding="utf-8") == "keep me"


@pytest.mark.parametrize(("command", "option", "name"), COMMANDS)
def test_an_unwritable_parent_stops_before_the_work(
    work: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
    option: str,
    name: str,
) -> None:
    # Not chmod: it doesn't stop root, which containers often run tests as.
    monkeypatch.setattr(_common.os, "access", lambda *args, **kwargs: False)

    result = _run(*command, option, str(tmp_path / name))

    _assert_clean_failure(result, work)
    assert "the folder isn't writable" in result.stderr


def test_drift_creates_the_parents_of_every_output(work: SimpleNamespace, tmp_path: Path) -> None:
    outs = [tmp_path / "a" / "d.json", tmp_path / "b" / "c" / "d.sarif", tmp_path / "e" / "d.md"]
    work.folders.extend(out.parent for out in outs)

    result = _run("drift", "--no-llm", *(arg for out in outs for arg in ("--out", str(out))))

    assert result.exit_code == 0, result.output
    assert json.loads(outs[0].read_text(encoding="utf-8"))["findings"] == []
    assert json.loads(outs[1].read_text(encoding="utf-8"))["version"] == "2.1.0"
    assert outs[2].read_text(encoding="utf-8") == work.reporter.to_markdown()


@pytest.mark.parametrize("nested_first", [False, True])
def test_drift_rejects_an_output_used_as_a_folder(
    work: SimpleNamespace, tmp_path: Path, nested_first: bool
) -> None:
    report = tmp_path / "report.json"
    nested = report / "other.md"
    first, second = (nested, report) if nested_first else (report, nested)

    result = _run("drift", "--no-llm", "--out", str(first), "--out", str(second))

    _assert_clean_failure(result, work)
    assert len(result.stderr.splitlines()) == 1
    assert str(report) in result.stderr
    assert "folder" in result.stderr
    assert not report.exists()


def test_drift_checks_every_output_before_the_work(work: SimpleNamespace, tmp_path: Path) -> None:
    (tmp_path / "blocked").touch()
    good, bad = tmp_path / "good" / "d.json", tmp_path / "blocked" / "d.md"

    result = _run("drift", "--no-llm", "--out", str(good), "--out", str(bad))

    _assert_clean_failure(result, work)
    assert str(bad) in result.stderr
    assert not good.exists()


@pytest.mark.parametrize(
    "data",
    [
        pytest.param([], id="empty-list"),
        pytest.param([{"fingerprint": "abc"}], id="list"),
        pytest.param({"version": "2.1.0", "runs": [{"results": []}]}, id="sarif"),
        pytest.param({}, id="no-findings"),
        pytest.param({"findings": None}, id="null-findings"),
        pytest.param({"findings": {"fingerprint": "abc"}}, id="findings-not-a-list"),
        pytest.param({"findings": ["abc"]}, id="finding-not-an-object"),
        pytest.param({"findings": [{"status": "stale"}]}, id="no-fingerprint"),
        pytest.param({"findings": [{"fingerprint": 1}]}, id="fingerprint-not-text"),
        pytest.param("report", id="string"),
        pytest.param(None, id="null"),
    ],
)
def test_a_baseline_that_is_not_a_report_stops_before_the_work(
    work: SimpleNamespace, tmp_path: Path, data: Any
) -> None:
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "new" / "report.json"

    result = _run("drift", "--no-llm", "--baseline", str(baseline), "--out", str(out))

    _assert_clean_failure(result, work)
    assert "not a Glowfin JSON report" in result.stderr
    assert not out.parent.exists()


@pytest.mark.parametrize("text", [None, "{not json"], ids=["missing", "malformed"])
def test_an_unreadable_baseline_stops_before_the_work(
    work: SimpleNamespace, tmp_path: Path, text: str | None
) -> None:
    baseline = tmp_path / "baseline.json"
    if text is not None:
        baseline.write_text(text, encoding="utf-8")

    result = _run("drift", "--no-llm", "--baseline", str(baseline))

    _assert_clean_failure(result, work)
    assert "Can't read the baseline" in result.stderr


@pytest.mark.parametrize("include_old", [False, True], ids=["empty", "findings"])
def test_a_valid_baseline_is_applied(
    work: SimpleNamespace, tmp_path: Path, include_old: bool
) -> None:
    baseline = tmp_path / "baseline.json"
    old = DriftFinding("Old claim", "README.md", 1, "stale", 1.0)
    new = DriftFinding("New claim", "README.md", 2, "stale", 1.0)
    work.reporter = DriftReporter([old, new])
    report = DriftReporter([old] if include_old else []).to_json()
    baseline.write_text(json.dumps(report), encoding="utf-8")

    result = _run("drift", "--no-llm", "--format", "json", "--baseline", str(baseline))

    assert result.exit_code == 0, result.output
    assert work.calls == ["drift"]
    remaining = {f["fingerprint"] for f in json.loads(result.stdout)["findings"]}
    assert remaining == ({new.fingerprint} if include_old else {old.fingerprint, new.fingerprint})


def test_guide_rejects_an_existing_folder_as_output(work: SimpleNamespace, tmp_path: Path) -> None:
    result = _run("guide", "--out", str(tmp_path))
    _assert_clean_failure(result, work)
    assert "the output is a folder" in result.stderr
