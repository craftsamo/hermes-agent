"""An unnamed browser_exec drives a harness daemon of its own task (tools/browser_use_cli.py).

The harness names a daemon by BU_NAME alone and reuses any live one. With every unnamed call on
``default``, a second task reused the daemon the first had latched to the first task's browser (the
packaged Chromium is one per task), or shared its tab on a browser both drive (the real profile). Task
daemons end when idle instead of piling up until shutdown.
"""
import json
import stat
import threading
from types import SimpleNamespace

import pytest

import tools.browser_use_cli as bu_cli
from gateway.run import _profile_runtime_scope
from hermes_constants import hermes_home_key
from tools import browser_session as bs
from tools import browser_session_cloud as bs_cloud
from tools import browser_session_lifecycle as lifecycle


@pytest.fixture(autouse=True)
def harness(tmp_path, monkeypatch):
    """A fake CLI like browser-harness: one daemon per BU_NAME latches the endpoint of the call that
    started it and ``--reload`` stops it; ``reloads`` lists the stopped names. Each task gets its own
    packaged Chromium."""
    for name in ("BU_NAME", "BU_AUTOSPAWN", "BROWSER_USE_API_KEY", "BROWSER_CDP_URL"):
        monkeypatch.delenv(name, raising=False)
    cli = tmp_path / "browser-harness"
    cli.write_text(f'''#!/bin/sh
name="${{BU_NAME:-default}}"; latch="{tmp_path}/daemon-$name"
if [ "${{1:-}}" = "--reload" ]; then echo "$name" >> "{tmp_path}/reloads"; rm -f "$latch"; exit 0; fi
cat > /dev/null
[ -f "$latch" ] || echo "${{BU_CDP_URL}}${{BU_CDP_WS}}" > "$latch"
printf "%s %s" "$name" "$(cat "$latch")"
''', encoding="utf-8")
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [str(cli)])
    monkeypatch.setattr(bu_cli, "_driven_daemons", {})
    monkeypatch.setattr(bu_cli, "_task_daemon_used", {})
    monkeypatch.setattr(bu_cli, "_task_daemon_busy", {})
    monkeypatch.setattr(bu_cli, "_task_daemon_reaping", set())
    monkeypatch.setattr(bu_cli, "_exec_route_is_sidecar", {})
    monkeypatch.setattr(bu_cli, "_attach_vault_supervisor", lambda env, task_id: None)
    monkeypatch.setattr(bu_cli, "_real_profile_consented", lambda: False)
    monkeypatch.setattr("tools.browser_session_cdp.get_cdp_override", lambda: "")
    monkeypatch.setattr("tools.browser_session_cdp.get_cdp_override_raw", lambda: "")
    monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: None)
    monkeypatch.setattr(bs, "get_session_info", lambda key: {
        "cdp_url": f"ws://127.0.0.1:47000/devtools/browser/{key}", "features": {"local": True}})
    return tmp_path


def run(code="print(1)", **kw):
    """``(daemon name, endpoint its daemon latched)`` of one browser_exec."""
    result = json.loads(bu_cli.browser_exec(code, **kw))
    assert result.get("success"), result
    name, _, endpoint = result["output"].partition(" ")
    return name, endpoint


def reloads(harness):
    path = harness / "reloads"
    return path.read_text(encoding="utf-8-sig").split() if path.exists() else []


def age(name, seconds):
    for daemon in bu_cli._task_daemon_used:
        if daemon[-1] == name:
            bu_cli._task_daemon_used[daemon] -= seconds


def test_two_unnamed_tasks_never_share_a_daemon():
    a, a_endpoint = run(task_id="task-a")
    b, b_endpoint = run(task_id="task-b")
    assert a_endpoint.endswith("/task-a")
    assert b_endpoint.endswith("/task-b")  # on one shared daemon, B drove A's browser
    assert a == bu_cli._task_daemon_name("task-a") != b == bu_cli._task_daemon_name("task-b")


def test_a_task_keeps_its_daemon_across_calls():
    first = run(task_id="task-a")
    assert run("print(2)", task_id="task-a") == first


def test_a_named_session_and_a_call_without_a_task_keep_their_daemons():
    assert run(task_id="task-a", session="r7k2")[0] == "r7k2"
    assert run()[0] == "default"
    assert bu_cli._task_daemon_used == {}  # neither is a task daemon, so neither is idle-reaped


def test_an_operator_bu_name_still_wins(monkeypatch):
    monkeypatch.setenv("BU_NAME", "pinned")
    assert run(task_id="task-a")[0] == "pinned"


def test_each_tasks_private_url_sidecar_is_its_own(monkeypatch):
    monkeypatch.setattr(bu_cli, "_code_url_verdict", lambda code: bu_cli._CodeUrlVerdict(None, True))
    code = 'new_tab("http://192.168.0.1/")'
    a, _ = run(code, task_id="task-a")
    b, _ = run(code, task_id="task-b")
    assert a == bu_cli._sidecar_daemon_name(bu_cli._task_daemon_name("task-a")) != b
    assert len(a) <= 64


def test_browser_use_direct_cloud_keeps_unnamed_calls_on_the_shared_default_daemon(monkeypatch):
    """The harness starts, and bills, a cloud browser per daemon name it spawns, so a task daemon there
    would cost one browser per task; only that route keeps the shared ``default`` daemon."""
    assert run(task_id="task-a")[0] == bu_cli._task_daemon_name("task-a")  # a local route: one per task
    assert run(task_id="task-b")[0] == bu_cli._task_daemon_name("task-b")

    monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: SimpleNamespace(name="browser-use"))
    monkeypatch.setattr(bu_cli, "_browser_use_api_key_set", lambda: True)
    monkeypatch.setattr(bu_cli, "_read_browser_cfg", lambda: {"cloud_provider": "browser-use"})
    assert run(task_id="task-a")[0] == run(task_id="task-b")[0] == "default"
    assert run(task_id="task-a", session="r7k2")[0] == "r7k2"  # a named session is its own daemon, as before


def test_an_idle_task_daemon_is_stopped_and_respawns_on_its_next_call(harness):
    a, _ = run(task_id="task-a")
    b, _ = run(task_id="task-b")
    age(a, 601)
    bu_cli.reap_idle_task_daemons(hermes_home_key(), idle_s=600)
    assert reloads(harness) == [a]
    assert [daemon[-1] for daemon in bu_cli._driven_daemons] == [b]
    assert run(task_id="task-a")[0] == a


def test_the_default_idle_time_follows_the_browser_inactivity_timeout(monkeypatch):
    assert bu_cli._task_daemon_idle_s() == bu_cli._TASK_DAEMON_IDLE_S
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", bu_cli._TASK_DAEMON_IDLE_S + 900)
    assert bu_cli._task_daemon_idle_s() == bu_cli._TASK_DAEMON_IDLE_S + 900


def test_a_daemon_in_use_is_never_reaped(harness):
    a, _ = run(task_id="task-a")
    daemon = next(d for d in bu_cli._task_daemon_used if d[-1] == a)
    bu_cli._task_daemon_busy[daemon] = 1
    age(a, 10_000)
    bu_cli.reap_idle_task_daemons(hermes_home_key(), idle_s=600)
    assert reloads(harness) == []
    assert bu_cli.idle_task_daemon_homes() == []


def test_a_task_daemon_stopped_by_a_swap_is_not_reaped_again(harness):
    run(task_id="task-a")
    bu_cli.stop_harness_daemons()
    age(bu_cli._task_daemon_name("task-a"), 10_000)
    bu_cli.reap_idle_task_daemons(hermes_home_key(), idle_s=600)
    assert reloads(harness) == [bu_cli._task_daemon_name("task-a")]  # the swap's stop only
    assert bu_cli._task_daemon_used == {}


class _WatchedCondition(threading.Condition):
    """The daemon condition, announcing each wait for a reap to finish."""

    def __init__(self, lock):
        super().__init__(lock)
        self.waiting = threading.Event()

    def wait_for(self, predicate, timeout=None):
        if not predicate():
            self.waiting.set()
        return super().wait_for(predicate, timeout)


def test_a_call_waits_out_the_reap_of_its_own_daemon(harness, monkeypatch):
    a, _ = run(task_id="task-a")
    age(a, 601)
    cv = _WatchedCondition(bu_cli._driven_daemons_lock)
    monkeypatch.setattr(bu_cli, "_daemon_cv", cv)
    order, entered, release = [], threading.Event(), threading.Event()
    real_reload, real_run = bu_cli._reload_daemons, bu_cli._run_cli_killing_process_group

    def slow_reload(daemons):
        entered.set()
        release.wait(10)
        real_reload(daemons)
        order.append("reload")

    def tracked_run(cmd, code, env, timeout):
        if "--reload" not in cmd:
            order.append("call")
        return real_run(cmd, code, env, timeout)
    monkeypatch.setattr(bu_cli, "_reload_daemons", slow_reload)
    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", tracked_run)
    reaper = threading.Thread(target=bu_cli.reap_idle_task_daemons, args=(hermes_home_key(), 600))
    reaper.start()
    assert entered.wait(10)
    caller = threading.Thread(target=run, kwargs={"task_id": "task-a"})
    caller.start()
    assert cv.waiting.wait(10)  # the call is held while its daemon is being stopped
    release.set()
    reaper.join(10)
    caller.join(10)
    assert order == ["reload", "call"]
    assert reloads(harness) == [a]


def test_a_call_does_not_run_while_its_daemon_is_still_being_stopped(harness, monkeypatch):
    a, _ = run(task_id="task-a")
    bu_cli._task_daemon_reaping.add(next(d for d in bu_cli._task_daemon_used if d[-1] == a))
    monkeypatch.setattr(bu_cli, "_REAP_WAIT_S", 0.05)
    launched, real_run = [], bu_cli._run_cli_killing_process_group
    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group",
                        lambda cmd, code, env, timeout: launched.append(cmd) or real_run(cmd, code, env, timeout))
    result = json.loads(bu_cli.browser_exec("print(1)", task_id="task-a"))
    assert "still being stopped" in result["error"]
    assert launched == []  # never driven while the stop could still land on it


def test_a_shutdown_during_a_reap_still_stops_the_daemons_not_yet_reached(harness, monkeypatch):
    names = {run(task_id=task)[0] for task in ("task-a", "task-b")}
    for name in names:
        age(name, 10_000)
    entered, release = threading.Event(), threading.Event()
    real_reload = bu_cli._reload_daemons

    def first_reload_blocks(daemons):
        if not entered.is_set():
            entered.set()
            release.wait(10)
        real_reload(daemons)
    monkeypatch.setattr(bu_cli, "_reload_daemons", first_reload_blocks)
    reaper = threading.Thread(target=bu_cli.reap_idle_task_daemons, args=(hermes_home_key(), 600))
    reaper.start()
    assert entered.wait(10)
    bu_cli.stop_harness_daemons()  # what shutdown runs, while the reaper is on its first daemon
    stopped_by_shutdown = reloads(harness)
    release.set()
    reaper.join(10)
    assert len(stopped_by_shutdown) == 1
    assert set(reloads(harness)) == names and len(reloads(harness)) == 2


def test_the_janitor_stops_idle_task_daemons(harness):
    a, _ = run(task_id="task-a")
    b, _ = run(task_id="task-b")
    age(a, 10_000)
    lifecycle.reap_idle_task_daemons()
    assert reloads(harness) == [a]
    assert [daemon[-1] for daemon in bu_cli._driven_daemons] == [b]


def test_the_janitor_stops_each_profiles_idle_daemons_under_that_profile(harness, tmp_path, monkeypatch):
    """Building the harness env needs the owning profile's scope, which the janitor (outside every
    scope) re-enters per daemon owner."""
    monkeypatch.setenv("BH_RUNTIME_DIR", str(tmp_path / "harness-runtime"))
    homes = tmp_path / "a", tmp_path / "b"
    for home, task in zip(homes, ("task-a", "task-b")):
        home.mkdir()
        with _profile_runtime_scope(home, hydrate_secrets=False):
            run(task_id=task)
        age(bu_cli._task_daemon_name(task), 10_000)
    scopes, real_reload = [], bu_cli._reload_daemons
    monkeypatch.setattr(bu_cli, "_reload_daemons", lambda daemons: scopes.append(hermes_home_key())
                        or real_reload(daemons))
    lifecycle.reap_idle_task_daemons()
    assert sorted(reloads(harness)) == sorted(bu_cli._task_daemon_name(task) for task in ("task-a", "task-b"))
    assert sorted(scopes) == sorted(hermes_home_key(home) for home in homes)  # each stop ran in its owner's scope
    assert bu_cli._driven_daemons == {}


def test_a_janitor_pass_stops_a_bounded_number_of_daemons_and_the_next_pass_the_rest(harness):
    tasks = [f"task-{n}" for n in range(lifecycle.IDLE_DAEMON_STOPS_PER_PASS + 2)]
    names = [run(task_id=task)[0] for task in tasks]
    for name in names:
        age(name, 10_000)
    lifecycle.reap_idle_task_daemons()
    assert len(reloads(harness)) == lifecycle.IDLE_DAEMON_STOPS_PER_PASS  # the rest wait for the next pass
    assert len(bu_cli._driven_daemons) == 2
    lifecycle.reap_idle_task_daemons()
    assert sorted(reloads(harness)) == sorted(names)
    assert bu_cli._driven_daemons == {}


def test_reap_idle_task_daemons_stops_at_most_max_stops(harness):
    names = [run(task_id=task)[0] for task in ("task-a", "task-b", "task-c")]
    for name in names:
        age(name, 10_000)
    bu_cli.reap_idle_task_daemons(hermes_home_key(), idle_s=600, max_stops=2)
    assert len(reloads(harness)) == 2
    assert bu_cli.idle_task_daemon_homes() == [hermes_home_key()]  # one still idle: the next pass takes it


@pytest.fixture
def real_janitor_thread(monkeypatch):
    """The real ``start_cleanup_thread`` with an inert janitor body, and its thread stopped afterwards."""
    stop = threading.Event()
    monkeypatch.setattr(lifecycle, "start_cleanup_thread", lifecycle._start_cleanup_thread_unpatched)
    monkeypatch.setattr(lifecycle, "_janitor", lambda: stop.wait(30))
    monkeypatch.setattr(bs, "_cleanup_thread", None)
    monkeypatch.setattr(bs, "_cleanup_running", False)
    yield
    stop.set()
    if bs._cleanup_thread is not None:
        bs._cleanup_thread.join(5)


def test_a_route_without_a_session_still_starts_the_janitor_that_reaps_task_daemons(
        real_janitor_thread, monkeypatch):
    """A CDP override (/browser connect) never calls ``get_session_info``, which used to be the only
    thing starting the janitor: its task daemons would pile up until exit."""
    monkeypatch.setattr("tools.browser_session_cdp.get_cdp_override", lambda: "http://127.0.0.1:9400")
    monkeypatch.setattr("tools.browser_session_cdp.resolve_cdp_override", lambda url: url)
    monkeypatch.setattr(bs, "get_session_info", lambda key: pytest.fail("the override route builds no session"))
    assert bs._cleanup_thread is None
    assert run(task_id="t")[0] == bu_cli._task_daemon_name("t")
    janitor = bs._cleanup_thread
    assert janitor is not None and janitor.is_alive()
    run("print(2)", task_id="t")
    assert bs._cleanup_thread is janitor  # idempotent: one janitor, not one per call


def test_a_call_without_a_task_daemon_does_not_start_the_janitor(real_janitor_thread):
    run(session="r7k2")
    assert bs._cleanup_thread is None


def test_one_profiles_failed_stop_does_not_hold_back_the_others(harness, tmp_path, monkeypatch):
    monkeypatch.setenv("BH_RUNTIME_DIR", str(tmp_path / "harness-runtime"))
    homes = tmp_path / "a", tmp_path / "b"
    for home, task in zip(homes, ("task-a", "task-b")):
        home.mkdir()
        with _profile_runtime_scope(home, hydrate_secrets=False):
            run(task_id=task)
        age(bu_cli._task_daemon_name(task), 10_000)
    real_reap, tried = bu_cli.reap_idle_task_daemons, []

    def flaky_reap(home_key, idle_s=None, max_stops=None):
        tried.append(home_key)
        if len(tried) == 1:
            raise RuntimeError("boom")
        real_reap(home_key, idle_s, max_stops)
    monkeypatch.setattr(bu_cli, "reap_idle_task_daemons", flaky_reap)
    lifecycle.reap_idle_task_daemons()
    assert sorted(tried) == sorted(hermes_home_key(home) for home in homes)
    assert len(reloads(harness)) == 1
