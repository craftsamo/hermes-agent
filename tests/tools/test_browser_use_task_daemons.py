"""An unnamed browser_exec of a task with a browser of its own drives a harness daemon of its own.

The harness names a daemon by BU_NAME alone, and a daemon stays on the endpoint it started on: with every
unnamed call on ``default``, a second task whose browser is another one (a packaged Chromium per task, a
provider session per task) could not drive it. A browser several tasks drive (persistent profile, real
profile, CDP override, direct cloud) keeps the shared ``default`` daemon, where ``BH_OWNER`` gives every
conversation its own tab. A task daemon is a named daemon to the idle expiry
(``session_lifecycle._stop_idle_named_daemons``), never stopped before 10 minutes idle and never under a call.
"""
import json
import os
import re
import stat
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest

import tools.browser_use_cli as bu_cli
from browser import lightpanda as browser_lightpanda
from browser import session as bs
from browser import session_cdp
from browser import session_cloud as bs_cloud
from browser import session_lifecycle as lifecycle
from browser import session_real_profile as rp
from gateway.run import _profile_runtime_scope
from hermes_constants import hermes_home_key
from tests.waiting import wait_until
from tools.browser_harness_dirs import daemon_env, harness_pid_file, sidecar_daemon_name, task_daemon_name

_BU_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_LAN_CODE = 'new_tab("http://192.168.0.1/")'
_SHARED_ENDPOINT = "ws://127.0.0.1:47100/devtools/browser/shared"
_REAL_GET_CDP_OVERRIDE = session_cdp.get_cdp_override
_REAL_GET_CDP_OVERRIDE_RAW = session_cdp.get_cdp_override_raw


def endpoint_of(cache_key):
    return f"ws://127.0.0.1:47000/devtools/browser/{cache_key}"


class Call(NamedTuple):
    """What one browser_exec handed the harness, and the endpoint the daemon it reached is latched to."""

    name: str
    owner: str
    handed: str
    latched: str


@pytest.fixture(autouse=True)
def harness(tmp_path, monkeypatch):
    """A fake CLI like browser-harness: one daemon per BU_NAME latches the endpoint of the call that
    started it, ``--reload`` stops it (``reloads`` lists the stopped names), and a call of a name with a
    ``hold-<name>`` file runs until the file is removed."""
    for name in ("BU_NAME", "BU_AUTOSPAWN", "BU_CDP_URL", "BU_CDP_WS", "BROWSER_USE_API_KEY", "BROWSER_CDP_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BH_HOME", str(tmp_path / "bh"))  # the daemons' lease and activity files stay in tmp
    cli = tmp_path / "browser-harness"
    cli.write_text(f'''#!/bin/sh
name="${{BU_NAME:-default}}"; latch="{tmp_path}/daemon-$name"; handed="${{BU_CDP_URL}}${{BU_CDP_WS}}"
if [ "${{1:-}}" = "--reload" ]; then echo "$name" >> "{tmp_path}/reloads"; rm -f "$latch"; exit 0; fi
cat > /dev/null
while [ -e "{tmp_path}/hold-$name" ]; do sleep 0.05; done
[ -f "$latch" ] || echo "${{handed:--}}" > "$latch"
printf "%s\\t%s\\t%s\\t%s" "$name" "${{BH_OWNER:--}}" "${{handed:--}}" "$(cat "$latch")"
''', encoding="utf-8")
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [str(cli)])
    for state in ("_driven_daemons", "_daemon_owners", "_daemon_calls_in_flight", "_daemon_last_use",
                  "_exec_route_is_sidecar", "_real_profile_fallback", "_real_profile_fallback_choice"):
        monkeypatch.setattr(bu_cli, state, {})
    monkeypatch.setattr(bu_cli, "_real_profile_note_delivered", set())
    monkeypatch.setattr(bu_cli, "_attach_vault_supervisor", lambda env, task_id: None)
    monkeypatch.setattr(bu_cli, "_code_url_verdict", lambda code: bu_cli._CodeUrlVerdict(None, "192.168." in code))
    return tmp_path


@pytest.fixture(autouse=True)
def browsers(monkeypatch):
    """The real session layer with only the browsers faked: ``section`` is ``browser:`` in config.yaml,
    every cache key launches a Chromium of its own unless ``shared`` (a persistent profile)."""
    state = SimpleNamespace(section={}, shared=False, override="")
    for name in ("_active_sessions", "_session_last_activity", "_session_owner_homes", "_cleanup_failures"):
        monkeypatch.setattr(bs, name, {})
    monkeypatch.setattr(rp, "_running", {})

    def chromium(cache_key, *, fresh=False):
        shared = state.shared and not fresh
        info = bs._session_record("h", _SHARED_ENDPOINT if shared else endpoint_of(cache_key), {"local": True})
        info.update(launcher_key="profile:/udd" if shared else cache_key, shared_profile=shared)
        return info

    monkeypatch.setattr(bs, "_create_chromium_session", chromium)
    monkeypatch.setattr(bs, "_backend_dead", lambda info: False)
    monkeypatch.setattr(bs, "keeps_sign_ins", lambda key: state.shared)
    monkeypatch.setattr(bu_cli, "keeps_sign_ins", lambda key: state.shared)
    monkeypatch.setattr(browser_lightpanda, "using_lightpanda_engine", lambda: False)
    monkeypatch.setattr(bs_cloud, "browser_section", lambda: state.section)
    monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: None)
    monkeypatch.setattr(session_cdp, "get_cdp_override", lambda: state.override)
    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: state.override)
    monkeypatch.setattr(session_cdp, "ensure_cdp_supervisor", lambda key: None)
    return state


def run(code="print(1)", **kw):
    result = json.loads(bu_cli.browser_exec(code, **kw))
    assert result.get("success"), result
    return Call(*result["output"].split("\t"))


def reloads(harness):
    path = harness / "reloads"
    return path.read_text(encoding="utf-8-sig").split() if path.exists() else []


def driven():
    return sorted(daemon[-1] for daemon in bu_cli._driven_daemons)


def age(name, seconds=10_000):
    """Make daemon ``name`` look unused for ``seconds``, to this process (its call bookkeeping) and to any
    other (its shared activity stamp)."""
    [daemon] = [d for d in bu_cli._driven_daemons if d[-1] == name]
    bu_cli._daemon_last_use[daemon] -= seconds
    stamp = Path(f"{harness_pid_file(daemon_env({}, daemon))}.activity")
    then = stamp.stat().st_mtime - seconds
    os.utime(stamp, (then, then))


def cloud_provider(monkeypatch, name="browserbase"):
    """A cloud provider that opens one browser per cache key."""
    provider = SimpleNamespace(
        name=name, close_session=lambda session_id: True,
        create_session=lambda key: {"session_name": key, "bb_session_id": key, "features": {name: True},
                                    "cdp_url": f"wss://cloud.example/{key}"})
    monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: provider)


def direct_cloud(monkeypatch):
    """Browser Use direct cloud: the harness autospawns a cloud browser per daemon name."""
    cloud_provider(monkeypatch, "browser-use")
    monkeypatch.setattr(bu_cli, "_browser_use_api_key_set", lambda: True)


def real_profile(monkeypatch, browsers, fails_for=()):
    """Consented real-profile browsing; the profile of a browser in ``fails_for`` cannot be loaded."""
    browsers.section.update(use_real_profile=True, real_profile_browser="chrome")

    def cdp():
        choice = (browsers.section["real_profile_browser"], None)
        if choice[0] in fails_for:
            return None, "the profile is locked"
        rp._running[rp.real_profile_key()] = rp.ServedProfile(_SHARED_ENDPOINT, choice, (choice[0], "Default"))
        return _SHARED_ENDPOINT, None

    monkeypatch.setattr(rp, "real_profile_cdp", cdp)


# ── Own browsers ─────────────────────────────────────────────────────────────────────────────────────

def test_two_tasks_with_their_own_browsers_get_their_own_daemons_and_endpoints():
    a = run(task_id="task-a")
    b = run(task_id="task-b")
    assert a.handed == a.latched == endpoint_of("task-a")
    assert b.handed == b.latched == endpoint_of("task-b")  # on one shared daemon, B was on A's browser
    assert (a.name, b.name) == (task_daemon_name("task-a"), task_daemon_name("task-b"))
    assert a.name != b.name


def test_two_tasks_with_their_own_provider_sessions_get_their_own_daemons(monkeypatch):
    cloud_provider(monkeypatch)
    a, b = run(task_id="task-a"), run(task_id="task-b")
    assert a.latched == "wss://cloud.example/task-a" and b.latched == "wss://cloud.example/task-b"
    assert (a.name, b.name) == (task_daemon_name("task-a"), task_daemon_name("task-b"))


def test_a_task_keeps_its_daemon_and_tab_owner_across_calls():
    first = run(task_id="task-a", conversation="chat")
    assert run("print(2)", task_id="task-a", conversation="chat") == first
    assert first.owner != "-" and first.owner not in first.name


def test_a_named_session_and_an_operator_bu_name_keep_their_daemons(monkeypatch):
    assert run(task_id="task-a", session="r7k2").name == "r7k2"
    monkeypatch.setenv("BU_NAME", "pinned")
    assert run(task_id="task-a").name == "pinned"


def test_a_long_or_odd_task_id_gets_a_daemon_and_a_sidecar_of_its_own():
    """Task ids can be long, or hold characters a daemon name cannot: neither is truncated into another
    task's daemon, and both the daemon and its sidecar stay valid BU_NAMEs."""
    prefix = "t" * 200
    tasks = [prefix + "a", prefix + "b", "weird id/with:chars", "日本語のタスク"]
    daemons = [run(task_id=task).name for task in tasks]
    sidecars = [run(_LAN_CODE, task_id=task).name for task in tasks]
    assert len(set(daemons + sidecars)) == 2 * len(tasks)
    assert all(_BU_NAME_RE.match(name) for name in daemons + sidecars)


# ── Shared browsers ──────────────────────────────────────────────────────────────────────────────────

def _persistent_profile(monkeypatch, browsers):
    browsers.shared = True
    return _SHARED_ENDPOINT


def _connected_browser(monkeypatch, browsers):
    browsers.override = _SHARED_ENDPOINT
    return _SHARED_ENDPOINT


def _configured_cdp_url(monkeypatch, browsers):
    browsers.section.update(cdp_url=_SHARED_ENDPOINT)
    monkeypatch.setattr(session_cdp, "get_cdp_override", _REAL_GET_CDP_OVERRIDE)
    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", _REAL_GET_CDP_OVERRIDE_RAW)
    monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective",
                        lambda: {"browser": browsers.section})
    return _SHARED_ENDPOINT


def _operator_env(monkeypatch, browsers):
    monkeypatch.setenv("BU_CDP_WS", _SHARED_ENDPOINT)
    return _SHARED_ENDPOINT


def _real_profile(monkeypatch, browsers):
    real_profile(monkeypatch, browsers)
    return _SHARED_ENDPOINT


def _real_profile_from_the_session_layer(monkeypatch, browsers):
    real_profile(monkeypatch, browsers)
    monkeypatch.setattr(bu_cli, "_resolve_real_profile_cdp", lambda *a, **k: None)
    return _SHARED_ENDPOINT


def _direct_cloud(monkeypatch, browsers):
    direct_cloud(monkeypatch)
    return "-"


def _legacy_direct_cloud(monkeypatch, browsers):
    direct_cloud(monkeypatch)
    monkeypatch.setenv("BROWSER_USE_API_KEY", "bu-key")
    return "-"


@pytest.mark.parametrize("route", [
    _persistent_profile, _connected_browser, _configured_cdp_url, _operator_env, _real_profile,
    _real_profile_from_the_session_layer, _direct_cloud, _legacy_direct_cloud])
def test_two_conversations_on_one_shared_browser_share_default_with_their_own_tabs(route, monkeypatch, browsers):
    endpoint = route(monkeypatch, browsers)
    a = run(task_id="task-a", conversation="chat-a")
    b = run(task_id="task-b", conversation="chat-b")
    assert a.name == b.name == "default"
    assert a.handed == b.handed == endpoint
    assert a.owner != b.owner
    assert driven() == ["default"]  # no daemon, and on direct cloud no billed browser, per task
    assert bu_cli._daemon_owners == {}


def test_a_call_without_a_task_stays_on_the_default_daemon():
    assert run().name == "default"
    assert run(_LAN_CODE).name == sidecar_daemon_name("")


# ── Hybrid private-URL sidecar ───────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cloud", [None, cloud_provider, direct_cloud])
def test_each_tasks_private_url_sidecar_is_its_own(cloud, monkeypatch):
    """The sidecar browser is the task's own whatever the cloud route drives."""
    if cloud:
        cloud(monkeypatch)
    a, b = run(_LAN_CODE, task_id="task-a"), run(_LAN_CODE, task_id="task-b")
    assert a.latched == endpoint_of("task-a::local") and b.latched == endpoint_of("task-b::local")
    assert a.name == sidecar_daemon_name(task_daemon_name("task-a")) != b.name


def test_a_shared_sidecar_browser_and_a_sessions_sidecar_keep_their_names(browsers):
    browsers.shared = True
    a, b = run(_LAN_CODE, task_id="task-a"), run(_LAN_CODE, task_id="task-b")
    assert a.name == b.name == sidecar_daemon_name("")
    assert run(_LAN_CODE, task_id="task-a", session="r7k2").name == sidecar_daemon_name("r7k2")


# ── Fallback and recovery ────────────────────────────────────────────────────────────────────────────

def test_a_real_profile_fallback_drives_its_own_daemon_until_the_profile_is_reached_again(monkeypatch, browsers):
    real_profile(monkeypatch, browsers, fails_for=("chrome",))
    fallback = run(task_id="task-a")
    assert fallback.name == task_daemon_name("task-a") and fallback.latched == endpoint_of("task-a")
    assert run(task_id="task-a") == fallback  # the route stays on its fresh browser

    browsers.section["real_profile_browser"] = "brave"  # a new choice is tried again
    recovered = run(task_id="task-a")
    assert recovered.name == "default" and recovered.handed == recovered.latched == _SHARED_ENDPOINT


def test_a_local_request_that_falls_back_under_a_cloud_drives_the_tasks_sidecar(monkeypatch, browsers):
    real_profile(monkeypatch, browsers, fails_for=("chrome",))
    cloud_provider(monkeypatch)
    call = run(task_id="task-a", local=True)
    assert call.name == sidecar_daemon_name(task_daemon_name("task-a"))
    assert call.latched == endpoint_of("task-a::local")


# ── Backend swaps and failures ───────────────────────────────────────────────────────────────────────

def test_a_backend_swap_stops_task_daemons_and_moves_the_tasks_to_the_shared_one(harness, browsers):
    a = run(task_id="task-a")
    browsers.override = _SHARED_ENDPOINT
    bu_cli.stop_harness_daemons()  # what /browser connect runs
    assert reloads(harness) == [a.name]
    swapped = run(task_id="task-a")
    assert swapped.name == "default" and swapped.latched == _SHARED_ENDPOINT


def test_a_task_daemon_spawned_while_the_endpoint_is_republished_is_stopped(harness, browsers, monkeypatch):
    generation = {"value": 0}
    monkeypatch.setattr(bu_cli, "_live_generation", lambda: generation["value"])
    real_run = bu_cli._run_cli_killing_process_group

    def publishes_meanwhile(cmd, code, env, timeout):
        proc = real_run(cmd, code, env, timeout)
        if "--reload" not in cmd and not generation["value"]:
            generation["value"] = 1  # /browser connect published while this call's daemon was spawning
            browsers.override = _SHARED_ENDPOINT
        return proc

    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", publishes_meanwhile)
    a = run(task_id="task-a")
    assert a.latched == endpoint_of("task-a")
    assert reloads(harness) == [a.name]
    assert run(task_id="task-a").latched == _SHARED_ENDPOINT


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
    assert driven() == [task_daemon_name("task-a")]


# ── Idle expiry ──────────────────────────────────────────────────────────────────────────────────────

def test_the_janitor_stops_an_idle_task_daemon_and_the_next_call_respawns_it(harness):
    a, b = run(task_id="task-a").name, run(task_id="task-b").name
    age(a)  # task-b was used a moment ago
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == [a]
    assert driven() == [b]
    assert run(task_id="task-a").name == a


def test_the_default_daemon_and_its_sidecar_never_expire(harness, browsers):
    browsers.shared = True
    names = [run(task_id="task-a").name, run(_LAN_CODE, task_id="task-a").name]
    for name in names:
        age(name, 1_000_000)
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == []
    assert driven() == sorted(names)


def test_a_task_daemon_stays_while_another_process_has_used_it_recently(harness):
    """This process last saw the daemon long ago, but another process's call stamped its shared activity."""
    a = run(task_id="task-a").name
    [daemon] = bu_cli._driven_daemons
    bu_cli._daemon_last_use[daemon] -= 10_000
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == []
    assert run(task_id="task-a").name == a


@pytest.mark.parametrize("code", ["print(1)", _LAN_CODE], ids=["task daemon", "its sidecar"])
@pytest.mark.parametrize("owner_timeout, kept_at, stopped_at", [(120, 300, 700), (900, 700, 1000)])
def test_a_task_daemon_is_kept_for_ten_minutes_or_the_owners_longer_timeout(
        harness, monkeypatch, code, owner_timeout, kept_at, stopped_at):
    monkeypatch.setattr(bs, "_get_session_inactivity_timeout", lambda: owner_timeout)
    a = run(code, task_id="task-a").name
    age(a, kept_at)
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == []
    age(a, stopped_at - kept_at)
    lifecycle.cleanup_inactive_sessions()
    assert reloads(harness) == [a]


def test_a_named_session_and_its_sidecar_still_expire_at_the_owners_timeout(harness, monkeypatch):
    monkeypatch.setattr(bs, "_get_session_inactivity_timeout", lambda: 120)
    named = [run(session="r7k2").name, run(_LAN_CODE, session="r7k2").name]
    task = [run(task_id="task-a").name, run(_LAN_CODE, task_id="task-a").name]
    bs._active_sessions.clear()  # a named daemon a live record maps to is left to that record's teardown
    for name in named + task:
        age(name, 300)
    lifecycle.cleanup_inactive_sessions()
    assert sorted(reloads(harness)) == sorted(named)


def test_a_daemon_a_call_is_driving_is_never_stopped(harness):
    a = run(task_id="task-a").name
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
    scope) re-enters per daemon owner. The name follows the served profile's cache key."""
    monkeypatch.setenv("BH_RUNTIME_DIR", str(tmp_path / "harness-runtime"))
    homes = tmp_path / "a", tmp_path / "b"
    names = []
    for home, task in zip(homes, ("task-a", "task-b")):
        home.mkdir()
        with _profile_runtime_scope(home, hydrate_secrets=False):
            names.append(run(task_id=task).name)
            assert names[-1] == task_daemon_name(f"{task}@{hermes_home_key()}")
        age(names[-1])
    scopes, real_reload = [], bu_cli._reload_daemons
    monkeypatch.setattr(bu_cli, "_reload_daemons", lambda daemons: scopes.append(hermes_home_key())
                        or real_reload(daemons))
    lifecycle.cleanup_inactive_sessions()
    assert sorted(reloads(harness)) == sorted(names)
    assert sorted(scopes) == sorted(hermes_home_key(home) for home in homes)  # each stop ran in its owner's scope
    assert bu_cli._driven_daemons == {}


def test_a_task_daemon_starts_the_janitor_without_a_session_record(monkeypatch, browsers):
    """The call itself starts the janitor for a daemon that expires, whatever the session layer did. The
    shared ``default`` daemon never expires, so a call on it starts nothing."""
    starts = []
    monkeypatch.setattr(lifecycle, "start_cleanup_thread", lambda: starts.append(1))
    monkeypatch.setattr(bs, "get_session_info", lambda key: {"cdp_url": endpoint_of(key), "features": {"local": True}})
    browsers.override = _SHARED_ENDPOINT
    assert run(task_id="t").name == "default"
    assert starts == []
    browsers.override = ""
    assert run(task_id="t").name == task_daemon_name("t")
    assert starts == [1]
