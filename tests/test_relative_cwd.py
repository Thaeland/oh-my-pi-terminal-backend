"""Regression tests for relative cwd acceptance.

A relative ``terminal.cwd`` (observed in the wild as ``./home/jon//Projects``,
a fossil written by an old omp RPC shell that mis-resolved ``cd ~/X``) passed
``_usable_cwd`` whenever it happened to resolve against the *gateway process*
cwd — then every per-call ``cd`` inside the omp shell (a different cwd) failed
with "requested working directory ... is not accessible", and the poisoned
value kept being re-read from config for weeks.

Contract: a cwd is only usable when it is ABSOLUTE and enterable. Relative
paths are never what the user means (the desktop Workspace picker and
``hermes config set`` both produce absolute paths), so they must take the
same $HOME fallback as ``/root`` does.
"""
import os
import threading

import pytest

pytestmark = pytest.mark.skipif(os.geteuid() == 0, reason="needs non-root for access checks")


class _FakeUUID:
    def __init__(self, h):
        self.hex = h


def _make_env(plugin, tmp_path):
    env = object.__new__(plugin.OmpRpcEnvironment)
    env.cwd = str(tmp_path)
    env.timeout = 30
    env.task_id = "test"
    env._model = None
    env._process = None
    env._overlay_path = None
    env._lock = threading.Lock()
    env._bash_exclude = False
    env._clears_ok = True
    env._bash_since_clear = 0
    env._publish_live = lambda *a, **k: None
    env._finalize_live = lambda *a, **k: None
    return env


def test_usable_cwd_rejects_relative_path(plugin, tmp_path, monkeypatch):
    """A relative path that EXISTS from the process cwd must still be
    rejected — its meaning depends on whose cwd is doing the resolving."""
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path)
    assert os.path.isdir("sub")  # sanity: resolvable from process cwd
    assert plugin._usable_cwd("sub") is False
    assert plugin._usable_cwd("./home/jon//Projects") is False


def test_spawn_relative_cwd_falls_back_home(plugin, tmp_path, monkeypatch):
    """A relative config cwd must not reach Popen; spawn falls back to $HOME
    exactly like the /root case."""
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path)
    captured = {}

    def fake_popen(*a, **k):
        captured["cwd"] = k.get("cwd")
        raise FileNotFoundError(2, "No such file or directory: 'omp'")

    monkeypatch.setattr(plugin.subprocess, "Popen", fake_popen)
    with pytest.raises(plugin._OmpRpcError):
        plugin.OmpRpcEnvironment(cwd="sub", timeout=30, task_id="t", model=None)
    assert captured.get("cwd") == os.path.expanduser("~")


def test_cwd_marker_rejects_relative_report(plugin, tmp_path, monkeypatch):
    """A relative workingDir report from omp must not poison the session
    cwd — only absolute, enterable paths are accepted."""
    seq = iter([_FakeUUID("a" * 32), _FakeUUID("b" * 32)])
    monkeypatch.setattr(plugin.uuid, "uuid4", lambda: next(seq))
    env = _make_env(plugin, tmp_path)
    cwd_marker = f"__OMPCW_{'b' * 12}__"
    monkeypatch.chdir(tmp_path)
    (tmp_path / "elsewhere").mkdir()
    env._request = lambda *a, **k: {
        "output": f"out\n{cwd_marker}elsewhere\n",
        "exitCode": 0,
    }
    result = env._execute_locked("true", str(tmp_path), 30, None)
    assert "cwd_observed" not in result, f"relative cwd leaked: {result}"
    assert env.cwd == str(tmp_path)


def test_spawn_inaccessible_abs_cwd_falls_back_home(plugin, tmp_path, monkeypatch):
    """The original /root story, pinned end to end on the spawn side: an
    absolute but unenterable dir must never reach Popen; spawn falls back
    to $HOME."""
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(locked, 0)
    try:
        if os.access(locked, os.R_OK | os.X_OK):
            pytest.skip("cannot create an inaccessible dir for this user")
        captured = {}

        def fake_popen(*a, **k):
            captured["cwd"] = k.get("cwd")
            raise FileNotFoundError(2, "No such file or directory: 'omp'")

        monkeypatch.setattr(plugin.subprocess, "Popen", fake_popen)
        with pytest.raises(plugin._OmpRpcError):
            plugin.OmpRpcEnvironment(cwd=str(locked), timeout=30,
                                     task_id="t", model=None)
        assert captured.get("cwd") == os.path.expanduser("~")
    finally:
        os.chmod(locked, 0o755)
