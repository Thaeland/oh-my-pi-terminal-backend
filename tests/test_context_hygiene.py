"""Context-hygiene integration for omp >= 19.3.0.

B1: ready frame advertises supportsBashExcludeFromContext — bash requests
    must then carry excludeFromContext:true so Hermes command output never
    inflates the omp session's model context.
B2: the long-lived RPC session accumulates one bashExecution entry per
    execute(); after _CLEAR_CONTEXT_EVERY executions the plugin must send
    clear_context (env vars survive; only context entries drop). Runtimes
    without the command must degrade silently, once.
"""
import itertools
import os
import threading

import pytest


def _make_env(plugin, tmp_path):
    env = object.__new__(plugin.OmpRpcEnvironment)
    env.cwd = str(tmp_path)
    env.timeout = 30
    env.task_id = "test"
    env._model = None
    env._process = None
    env._overlay_path = None
    env._closed = False
    env._gen = 0
    env._pending = {}
    env._responses = {}
    env._chunks = {}
    env._ids = itertools.count()
    env._lock = threading.Lock()
    env._publish_live = lambda *a, **k: None
    env._finalize_live = lambda *a, **k: None
    # defaults the constructor would set
    env._ready = threading.Event()
    env._stderr_tail = []
    env._bash_exclude = False
    env._clears_ok = True
    env._bash_since_clear = 0
    return env


def _fake_request(calls, output="out\n"):
    def req(cmd_type, timeout, **payload):
        calls.append((cmd_type, payload))
        if cmd_type == "bash":
            return {"output": output, "exitCode": 0}
        return {}
    return req


# --- B1: excludeFromContext --------------------------------------------------

def test_exclude_flag_sent_when_runtime_supports_it(plugin, tmp_path):
    env = _make_env(plugin, tmp_path)
    env._bash_exclude = True
    calls = []
    env._request = _fake_request(calls)
    env._execute_locked("true", str(tmp_path), 30, None)
    bash_calls = [p for c, p in calls if c == "bash"]
    assert bash_calls, "no bash request issued"
    assert all(p.get("excludeFromContext") is True for p in bash_calls), \
        "bash request missing excludeFromContext:true"


def test_exclude_flag_applies_to_chunk_reads(plugin, tmp_path, monkeypatch):
    """Large outputs are fetched via follow-up tail/head bash calls; those
    must carry excludeFromContext too."""
    class _FakeUUID:
        def __init__(self, h):
            self.hex = h

    hexes = iter(["a" * 32, "b" * 32])  # size_marker, cwd_marker (in order)
    monkeypatch.setattr(plugin.uuid, "uuid4", lambda: _FakeUUID(next(hexes)))
    sm, cm = "__OMPSZ_" + "a" * 12 + "__", "__OMPCW_" + "b" * 12 + "__"
    env = _make_env(plugin, tmp_path)
    env._bash_exclude = True
    calls = []

    def req(cmd_type, timeout, **payload):
        calls.append((cmd_type, payload))
        cmd = payload.get("command", "")
        if cmd.startswith("tail -c"):
            return {"output": "RkdISUo=", "exitCode": 0}  # 8 b64 bytes
        return {"output": f"\n{sm}12{sm}\nQUJD\n{cm}{tmp_path}\n", "exitCode": 0}

    env._request = req
    result = env._execute_locked("true", str(tmp_path), 30, None)
    chunk_calls = [p for c, p in calls
                   if c == "bash" and p.get("command", "").startswith("tail -c")]
    assert chunk_calls, "chunk read never happened (harness broken)"
    assert all(p.get("excludeFromContext") is True for p in chunk_calls)
    assert "truncated" not in result["output"]


def test_exclude_flag_omitted_when_runtime_lacks_capability(plugin, tmp_path):
    env = _make_env(plugin, tmp_path)
    env._bash_exclude = False
    calls = []
    env._request = _fake_request(calls)
    env._execute_locked("true", str(tmp_path), 30, None)
    bash_calls = [p for c, p in calls if c == "bash"]
    assert bash_calls
    assert all("excludeFromContext" not in p for p in bash_calls), \
        "must not send excludeFromContext to older runtimes"


def test_chunk_reads_omit_flag_when_capability_absent(plugin, tmp_path, monkeypatch):
    """The chunk-read path must honor the capability gate too."""
    class _FakeUUID:
        def __init__(self, h):
            self.hex = h

    hexes = iter(["a" * 32, "b" * 32])
    monkeypatch.setattr(plugin.uuid, "uuid4", lambda: _FakeUUID(next(hexes)))
    sm, cm = "__OMPSZ_" + "a" * 12 + "__", "__OMPCW_" + "b" * 12 + "__"
    env = _make_env(plugin, tmp_path)
    env._bash_exclude = False
    calls = []

    def req(cmd_type, timeout, **payload):
        calls.append((cmd_type, payload))
        cmd = payload.get("command", "")
        if cmd.startswith("tail -c"):
            return {"output": "RkdISUo=", "exitCode": 0}
        return {"output": f"\n{sm}12{sm}\nQUJD\n{cm}{tmp_path}\n", "exitCode": 0}

    env._request = req
    env._execute_locked("true", str(tmp_path), 30, None)
    chunk_calls = [p for c, p in calls
                   if c == "bash" and p.get("command", "").startswith("tail -c")]
    assert chunk_calls, "chunk read never happened (harness broken)"
    assert all("excludeFromContext" not in p for p in chunk_calls)


def test_ready_frame_parses_capability(plugin, tmp_path):
    import json

    class _Proc:
        def __init__(self, lines):
            self.stdout = iter(lines)
        def poll(self):
            return None

    ready = json.dumps({"type": "ready", "protocolVersion": 1,
                        "supportsBashExcludeFromContext": True}) + "\n"
    env = _make_env(plugin, tmp_path)
    env._process = _Proc([ready])
    env._fail_all_pending = lambda *a, **k: None
    env._read_loop()
    assert env._bash_exclude is True


def test_ready_frame_without_capability_keeps_flag_false(plugin, tmp_path):
    import json

    class _Proc:
        def __init__(self, lines):
            self.stdout = iter(lines)
        def poll(self):
            return None

    ready = json.dumps({"type": "ready", "protocolVersion": 1}) + "\n"
    env = _make_env(plugin, tmp_path)
    env._process = _Proc([ready])
    env._fail_all_pending = lambda *a, **k: None
    env._read_loop()
    assert env._bash_exclude is False


def test_ready_frame_resets_stale_capability_on_downgrade_respawn(plugin, tmp_path):
    """Respawn after an omp downgrade: a ready frame lacking the flag must
    reset a leftover True so the field is never sent to the old runtime."""
    import json

    class _Proc:
        def __init__(self, lines):
            self.stdout = iter(lines)
        def poll(self):
            return None

    ready = json.dumps({"type": "ready", "protocolVersion": 1,
                        "supportsBashExcludeFromContext": False}) + "\n"
    env = _make_env(plugin, tmp_path)
    env._bash_exclude = True  # stale from previous generation
    env._process = _Proc([ready])
    env._fail_all_pending = lambda *a, **k: None
    env._read_loop()
    assert env._bash_exclude is False


# --- B2: periodic clear_context ------------------------------------------------

def test_clear_context_fires_at_threshold(plugin, tmp_path, monkeypatch):
    monkeypatch.setattr(plugin, "_CLEAR_CONTEXT_EVERY", 3)
    env = _make_env(plugin, tmp_path)
    calls = []
    env._request = _fake_request(calls)
    for _ in range(2):
        env._execute_locked("true", str(tmp_path), 30, None)
    assert not any(c == "clear_context" for c, _ in calls), \
        "cleared too early"
    env._execute_locked("true", str(tmp_path), 30, None)
    assert any(c == "clear_context" for c, _ in calls), \
        "clear_context not sent after threshold executions"
    # counter resets: a 4th execute must not clear again immediately
    calls.clear()
    env._execute_locked("true", str(tmp_path), 30, None)
    assert not any(c == "clear_context" for c, _ in calls)


def test_clear_context_failure_disables_and_never_breaks_execute(plugin, tmp_path, monkeypatch):
    monkeypatch.setattr(plugin, "_CLEAR_CONTEXT_EVERY", 1)
    env = _make_env(plugin, tmp_path)
    calls = []

    def req(cmd_type, timeout, **payload):
        calls.append((cmd_type, payload))
        if cmd_type == "bash":
            return {"output": "out\n", "exitCode": 0}
        raise plugin._OmpRpcError("unknown command clear_context")

    env._request = req
    r = env._execute_locked("true", str(tmp_path), 30, None)  # must not raise
    assert r["returncode"] == 0
    assert any(c == "clear_context" for c, _ in calls)
    calls.clear()
    env._execute_locked("true", str(tmp_path), 30, None)
    assert not any(c == "clear_context" for c, _ in calls), \
        "unsupported clear_context must be attempted once, not every call"


def test_clear_counter_resets_on_spawn(plugin, tmp_path, monkeypatch):
    """A respawned session has an empty context: the counter must not carry
    over, and a prior clear rejection must be forgiven (omp may have been
    upgraded between generations)."""
    env = _make_env(plugin, tmp_path)
    env._bash_since_clear = 7
    env._clears_ok = False

    class _ReadyProc:
        pid = 4242

        def __init__(self):
            self.stdin = None
            self.stdout = iter(())
            self.stderr = None

        def poll(self):
            return None

    def fake_popen(cmd, **kw):
        env._ready.set()
        return _ReadyProc()

    monkeypatch.setattr(plugin.subprocess, "Popen", fake_popen)
    env._spawn()
    assert env._bash_since_clear == 0
    assert env._clears_ok is True


# --- abort paths and transient clear failures ---------------------------------

def test_timeout_path_skips_hygiene(plugin, tmp_path, monkeypatch):
    """After aborting a timed-out command the shell may still be busy; the
    clear must not fire on the 124 path (it would queue behind the aborted
    command and burn its full timeout)."""
    monkeypatch.setattr(plugin, "_CLEAR_CONTEXT_EVERY", 1)
    env = _make_env(plugin, tmp_path)
    env._send = lambda obj: None
    calls = []

    def req(cmd_type, timeout, **payload):
        calls.append((cmd_type, payload))
        raise TimeoutError("omp RPC bash timed out")

    env._request = req
    r = env._execute_locked("sleep 999", str(tmp_path), 30, None)
    assert r["returncode"] == 124
    assert not any(c == "clear_context" for c, _ in calls), \
        "hygiene must be skipped on the abort/124 path"
    assert env._clears_ok is True


def test_cancelled_path_skips_hygiene(plugin, tmp_path, monkeypatch):
    """omp-cancelled commands share the busy-shell risk with timeouts."""
    monkeypatch.setattr(plugin, "_CLEAR_CONTEXT_EVERY", 1)
    env = _make_env(plugin, tmp_path)
    calls = []

    def req(cmd_type, timeout, **payload):
        calls.append((cmd_type, payload))
        if cmd_type == "bash":
            return {"cancelled": True, "output": "", "exitCode": 0}
        return {}

    env._request = req
    r = env._execute_locked("true", str(tmp_path), 30, None)
    assert r["returncode"] == 124
    assert not any(c == "clear_context" for c, _ in calls)


def test_clear_timeout_is_transient_and_retried(plugin, tmp_path, monkeypatch):
    """A clear_context timeout is not a rejection: hygiene stays enabled and
    retries on a later execution."""
    monkeypatch.setattr(plugin, "_CLEAR_CONTEXT_EVERY", 1)
    env = _make_env(plugin, tmp_path)
    calls = []

    def req(cmd_type, timeout, **payload):
        calls.append((cmd_type, payload))
        if cmd_type == "bash":
            return {"output": "out\n", "exitCode": 0}
        raise TimeoutError("omp RPC clear_context timed out")

    env._request = req
    env._execute_locked("true", str(tmp_path), 30, None)
    assert env._clears_ok is True, "timeout must not latch hygiene off"
    env._execute_locked("true", str(tmp_path), 30, None)
    assert sum(1 for c, _ in calls if c == "clear_context") == 2, \
        "transient clear failure must be retried"
