"""An unnamed browser_exec drives a harness daemon of its own task (tools/browser_use_cli.py).

The harness names a daemon by BU_NAME alone and reuses any live one. With every unnamed call on
``default``, a second task reused the daemon the first had latched to the first task's browser (the
packaged Chromium is one per task), or shared its tab on a browser both drive (the real profile). A task
daemon is a named daemon to the idle expiry (``session_lifecycle._stop_idle_named_daemons``): the browser
janitor stops it once nothing has used it, never under a call.
"""
import json
import os
import re
import stat
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.browser_use_cli as bu_cli
from browser import session as bs
from browser import session_cloud as bs_cloud
from browser import session_lifecycle as lifecycle
from gateway.run import _profile_runtime_scope
from hermes_constants import hermes_home_key
from tests.waiting import wait_until
from tools.browser_harness_dirs import daemon_env, harness_pid_file, sidecar_daemon_name, task_daemon_name

_BU_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@pytest.fixture(autouse=True)
def harness(tmp_path, monkeypatch):
    """A fake CLI like browser-harness: one daemon per BU_NAME latches the endpoint of the call that
    started it, ``--reload`` stops it (``reloads`` lists the stopped names), and a call of a name with a
    ``hold-<name>`` file runs until the file is removed. Each task gets its own packaged Chromium."""
    for name in ("BU_NAME", "BU_AUTOSPAWN", "BROWSER_USE_API_KEY", "BROWSER_CDP_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BH_HOME", str(tmp_path / "bh"))  # the daemons' lease and activity files stay in tmp
    cli = tmp_path / "browser-harness"
    cli.write_text(f'''#!/bin/sh
name="${{BU_NAME:-default}}"; latch="{tmp_path}/daemon-$name"
if [ "${{1:-}}" = "--reload" ]; then echo "$name" >> "{tmp_path}/reloads"; rm -f "$latch"; exit 0; fi
cat > /dev/null
while [ -e "{tmp_path}/hold-$name" ]; do sleep 0.05; done
[ -f "$latch" ] || echo "${{BU_CDP_URL}}${{BU_CDP_WS}}" > "$latch"
printf "%s %s" "$name" "$(cat "$latch")"
''', encoding="utf-8")
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [str(cli)])
    for state in ("_driven_daemons", "_daemon_owners", "_daemon_calls_in_flight", "_daemon_last_use",
                  "_exec_route_is_sidecar"):
        monkeypatch.setattr(bu_cli, state, {})
    monkeypatch.setattr(bu_cli, "_task_daemons", set())
    monkeypatch.setattr(bu_cli, "_attach_vault_supervisor", lambda env, task_id: None)
    monkeypatch.setattr(bu_cli, "_real_profile_consented", lambda: False)
    monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: "")
    monkeypatch.setattr("browser.session_cdp.get_cdp_override_raw", lambda: "")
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


def age(name, seconds=10_000):
    """Make daemon ``name`` look unused for ``seconds``, to this process (its call bookkeeping) and to any
    other (its shared activity stamp)."""
    [daemon] = [d for d in bu_cli._driven_daemons if d[-1] == name]
    bu_cli._daemon_last_use[daemon] -= seconds
    stamp = Path(f"{harness_pid_file(daemon_env({}, daemon))}.activity")
    then = stamp.stat().st_mtime - seconds
    os.utime(stamp, (then, then))


def direct_cloud(monkeypatch):
    """Browser Use direct cloud: the harness autospawns a cloud browser per daemon name."""
    monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: SimpleNamespace(name="browser-use"))
    monkeypatch.setattr(bu_cli, "_browser_use_api_key_set", lambda: True)
    monkeypatch.setattr(bu_cli, "_read_browser_cfg", lambda: {"cloud_provider": "browser-use"})


def test_two_unnamed_tasks_never_share_a_daemon():
    a, a_endpoint = run(task_id="task-a")
    b, b_endpoint = run(task_id="task-b")
    assert a_endpoint.endswith("/task-a")
    assert b_endpoint.endswith("/task-b")  # on one shared daemon, B drove A's browser
    assert a == task_daemon_name("task-a") != b == task_daemon_name("task-b")


def test_a_task_keeps_its_daemon_across_calls():
    first = run(task_id="task-a")
    assert run("print(2)", task_id="task-a") == first


def test_a_named_session_and_a_call_without_a_task_keep_their_daemons():
    assert run(task_id="task-a", session="r7k2")[0] == "r7k2"
    assert run()[0] == "default"


def test_an_operator_bu_name_still_wins(monkeypatch):
    monkeypatch.setenv("BU_NAME", "pinned")
    assert run(task_id="task-a")[0] == "pinned"


def test_each_tasks_private_url_sidecar_is_its_own(monkeypatch):
    monkeypatch.setattr(bu_cli, "_code_url_verdict", lambda code: bu_cli._CodeUrlVerdict(None, True))
    code = 'new_tab("http://192.168.0.1/")'
    a, _ = run(code, task_id="task-a")
    b, _ = run(code, task_id="task-b")
    assert a == sidecar_daemon_name(task_daemon_name("task-a")) != b


def test_a_long_task_id_still_gets_a_daemon_and_a_sidecar_of_its_own(monkeypatch):
    """Task ids can be long, or hold characters a daemon name cannot: neither is truncated into another
    task's daemon, and both the daemon and its sidecar stay valid BU_NAMEs."""
    monkeypatch.setattr(bu_cli, "_code_url_verdict", lambda code: bu_cli._CodeUrlVerdict(None, True))
    prefix = "t" * 200
    tasks = [prefix + "a", prefix + "b", "weird id/with:chars"]
    daemons = [run(task_id=task)[0] for task in tasks]
    sidecars = [run('new_tab("http://192.168.0.1/")', task_id=task)[0] for task in tasks]
    assert len(set(daemons + sidecars)) == 2 * len(tasks)
    assert all(_BU_NAME_RE.match(name) for name in daemons + sidecars)


def test_browser_use_direct_cloud_keeps_unnamed_calls_on_the_shared_default_daemon(monkeypatch):
    """The harness starts, and bills, a cloud browser per daemon name it spawns, so a task daemon there
    would cost one browser per task; only that route keeps the shared ``default`` daemon."""
    assert run(task_id="task-a")[0] == task_daemon_name("task-a")  # a local route: one per task
    assert run(task_id="task-b")[0] == task_daemon_name("task-b")

    direct_cloud(monkeypatch)
    assert run(task_id="task-a")[0] == run(task_id="task-b")[0] == "default"
    assert run(task_id="task-a", session="r7k2")[0] == "r7k2"  # a named session is its own daemon, as before


def test_direct_cloud_allocates_no_task_daemon_for_any_task(harness, monkeypatch):
    direct_cloud(monkeypatch)
    assert {run(task_id=task)[0] for task in ("task-a", "task-b", "task-c")} == {"default"}
    assert [daemon[-1] for daemon in bu_cli._driven_daemons] == ["default"]
    assert sorted(path.name for path in harness.glob("daemon-*")) == ["daemon-default"]  # no browser spawned per task


def test_a_task_reattaches_to_the_new_endpoint_after_a_backend_swap(monkeypatch):
    """A daemon latches its endpoint at spawn: after /browser connect swaps the backend, the stop that swap
    runs lets the task's next call spawn its same-named daemon on the new endpoint, not the old browser."""
    a, endpoint = run(task_id="task-a")
    assert endpoint.endswith("/task-a")
    monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: "ws://127.0.0.1:9400/devtools/browser/new")
    assert run(task_id="task-a")[1] == endpoint  # still the old latched one until the swap stops it
    bu_cli.stop_harness_daemons()
    assert run(task_id="task-a") == (a, "ws://127.0.0.1:9400/devtools/browser/new")
    assert run(task_id="task-b")[1] == "ws://127.0.0.1:9400/devtools/browser/new"


def test_a_daemon_spawned_while_the_endpoint_is_republished_is_stopped_and_respawned(harness, monkeypatch):
    generation = {"value": 0}
    monkeypatch.setattr(bu_cli, "_live_generation", lambda: generation["value"])
    real_run = bu_cli._run_cli_killing_process_group

    def publishes_meanwhile(cmd, code, env, timeout):
        proc = real_run(cmd, code, env, timeout)
        if "--reload" not in cmd and not generation["value"]:
            generation["value"] = 1  # /browser connect published while this call's daemon was spawning
            monkeypatch.setattr("browser.session_cdp.get_cdp_override",
                                lambda: "ws://127.0.0.1:9400/devtools/browser/new")
        return proc
    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", publishes_meanwhile)
    a, endpoint = run(task_id="task-a")
    assert endpoint.endswith("/task-a")
    assert reloads(harness) == [a]  # the daemon that spawned on the old endpoint is stopped
    assert run(task_id="task-a") == (a, "ws://127.0.0.1:9400/devtools/browser/new")


@pytest.mark.parametrize("failure", [OSError("launch failed"), RuntimeError("boom")])
def test_a_call_that_fails_still_releases_its_daemon(failure, monkeypatch):
    def fails(cmd, code, env, timeout):
        raise failure
    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", fails)
    try:
        bu_cli.browser_exec("print(1)", task_id="task-a")
    except RuntimeError:
        pass
    assert bu_cli._daemon_calls_in_flight == {}  # a count left behind would make the daemon unexpirable
    assert [daemon[-1] for daemon in bu_cli._driven_daemons] == [task_daemon_name("task-a")]


def test_the_janitor_stops_an_idle_task_daemon_and_the_next_call_respawns_it(harness):
    a, _ = run(task_id="task-a")
    b, _ = run(task_id="task-b")
    unnamed = run()[0]
    for name in (a, unnamed):  # task-b was used a moment ago
        age(name)
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == [a]  # only the idle task daemon: not the used one, not the shared default
    assert sorted(daemon[-1] for daemon in bu_cli._driven_daemons) == sorted([b, unnamed])
    assert run(task_id="task-a")[0] == a


def test_a_task_daemon_stays_while_another_process_has_used_it_recently(harness):
    """This process last saw the daemon long ago, but another process's call stamped its shared activity."""
    a, _ = run(task_id="task-a")
    [daemon] = bu_cli._driven_daemons
    bu_cli._daemon_last_use[daemon] -= 10_000
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == []
    assert run(task_id="task-a")[0] == a


@pytest.mark.parametrize("owner_timeout, kept_at, stopped_at", [(120, 300, 700), (900, 700, 1000)])
def test_a_task_daemon_is_kept_for_ten_minutes_or_the_owners_longer_timeout(
        harness, monkeypatch, owner_timeout, kept_at, stopped_at):
    """A person reading a result and replying takes longer than a session browser's inactivity timeout, so
    a task daemon (and the page its conversation relies on) outlives it: ``max(600 s, owner timeout)``."""
    monkeypatch.setattr(bs, "_get_session_inactivity_timeout", lambda: owner_timeout)
    a, _ = run(task_id="task-a")
    age(a, kept_at)
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == []
    age(a, stopped_at - kept_at)
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == [a]
    assert bu_cli._task_daemons == set()  # forgotten with the daemon


def test_a_named_session_daemon_still_expires_at_the_owners_timeout(harness, monkeypatch):
    monkeypatch.setattr(bs, "_get_session_inactivity_timeout", lambda: 120)
    named, task = run(session="r7k2")[0], run(task_id="task-a")[0]
    age(named, 300)
    age(task, 300)
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == [named]  # the task daemon beside it is below its floor


def test_a_task_daemons_sidecar_keeps_the_floor_and_a_sessions_sidecar_does_not(harness, monkeypatch):
    """Both sidecar names are ``_local_…``: the floor follows how the daemon was named, not its name."""
    monkeypatch.setattr(bu_cli, "_code_url_verdict", lambda code: bu_cli._CodeUrlVerdict(None, True))
    monkeypatch.setattr(bs, "_get_session_inactivity_timeout", lambda: 120)
    code = 'new_tab("http://192.168.0.1/")'
    task_sidecar, session_sidecar = run(code, task_id="task-a")[0], run(code, session="r7k2")[0]
    assert task_sidecar == sidecar_daemon_name(task_daemon_name("task-a"))
    assert session_sidecar == sidecar_daemon_name("r7k2")
    age(task_sidecar, 300)
    age(session_sidecar, 300)
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == [session_sidecar]
    age(task_sidecar, 400)
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == [session_sidecar, task_sidecar]


def test_task_daemon_marks_end_with_their_daemons(harness):
    run(task_id="task-a")
    run(task_id="task-b")
    run()
    assert bu_cli._task_daemons == {d for d in bu_cli._driven_daemons if d[-1] != "default"}
    bu_cli.stop_harness_daemons()  # what a backend swap or shutdown runs
    assert bu_cli._task_daemons == set()


def test_a_daemon_a_call_is_driving_is_never_stopped(harness):
    a = task_daemon_name("task-a")
    run(task_id="task-a")  # the daemon exists, and is old
    age(a)
    (harness / f"hold-{a}").write_text("")
    call = threading.Thread(target=run, kwargs={"task_id": "task-a"})
    call.start()
    try:
        assert wait_until(lambda: bool(bu_cli._daemon_calls_in_flight), timeout=30)
        age(a)  # a stale view of a daemon that a call is running on
        lifecycle.cleanup_inactive_sessions()
        assert reloads(harness) == []
    finally:
        (harness / f"hold-{a}").unlink()
        call.join(30)
    assert not call.is_alive() and bu_cli._daemon_calls_in_flight == {}
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == []  # the call's end counts as use: the idle clock starts then


def test_each_profiles_idle_task_daemon_is_stopped_under_that_profile(harness, tmp_path, monkeypatch):
    """Building the harness env needs the owning profile's scope, which the janitor (outside every
    scope) re-enters per daemon owner."""
    monkeypatch.setenv("BH_RUNTIME_DIR", str(tmp_path / "harness-runtime"))
    homes = tmp_path / "a", tmp_path / "b"
    tasks = ("task-a", "task-b")
    for home, task in zip(homes, tasks):
        home.mkdir()
        with _profile_runtime_scope(home, hydrate_secrets=False):
            run(task_id=task)
        age(task_daemon_name(task))
    scopes, real_reload = [], bu_cli._reload_daemons
    monkeypatch.setattr(bu_cli, "_reload_daemons", lambda daemons: scopes.append(hermes_home_key())
                        or real_reload(daemons))
    lifecycle.cleanup_inactive_sessions()
    assert sorted(reloads(harness)) == sorted(task_daemon_name(task) for task in tasks)
    assert sorted(scopes) == sorted(hermes_home_key(home) for home in homes)  # each stop ran in its owner's scope
    assert bu_cli._driven_daemons == {}


def test_a_call_that_drives_a_task_daemon_starts_the_janitor_that_expires_it(monkeypatch):
    """A CDP override (/browser connect) never calls ``get_session_info``, which used to be the only thing
    starting the janitor: its task daemons would wait until exit. The shared ``default`` daemon never
    expires, so a call on it starts nothing."""
    starts = []
    monkeypatch.setattr(lifecycle, "start_cleanup_thread", lambda: starts.append(1))
    monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: "http://127.0.0.1:9400")
    monkeypatch.setattr("browser.session_cdp.resolve_cdp_override", lambda url: url)
    monkeypatch.setattr(bs, "get_session_info", lambda key: pytest.fail("the override route builds no session"))
    run()
    assert starts == []
    assert run(task_id="t")[0] == task_daemon_name("t")
    assert starts == [1]
