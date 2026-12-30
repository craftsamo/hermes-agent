"""Bounded real-profile preparation: no writes through live browsers or expired budgets.

A ``browser_exec`` call resolves the real-profile browser (lock wait, snapshot, launch) BEFORE its harness
runs. Each step has its own cap, but together they could use up the whole tool call. The steps spend from one
preparation budget (``hermes_cli.browser_connect_prep``) that ``browser_exec`` opens per call. The budget is
cooperative: a step reads what is left between operations.

Refusing to overlay a copy a browser still holds is the launcher's job: the snapshot runs only as its
``prepare`` step, never when it attaches to (or waits on) a live holder, and a zombie is no holder. The
tests at the end pin that behaviour, which supersedes a guard inside the snapshot itself.
"""

import contextlib
import json
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from hermes_cli import browser_connect as bc
from hermes_cli import browser_connect_cookie_merge as cookie_merge
from hermes_cli import browser_connect_prep as prep
from browser import launcher
from browser import lightpanda as browser_lightpanda
from browser import session as bs
from browser import session_cloud as bs_cloud
from browser import session_real_profile as rp
from tools import browser_use_cli as cli
from tools.registry import registry


@pytest.fixture(autouse=True)
def _no_served_browser_and_a_fake_users_browser(tmp_path_factory, monkeypatch):
    """Never the machine's own browser; no served profile leaks between tests."""
    source = tmp_path_factory.mktemp("users-browser")
    (source / "Default").mkdir()
    monkeypatch.setattr(rp, "_running", {})
    monkeypatch.setattr(bc, "real_profile_data_dir", lambda *_a, **_k: str(source))


@pytest.fixture
def isolated_launcher(tmp_path, monkeypatch):
    """No launched browser leaks between tests; launch records stay in the test's own dir."""
    records = tmp_path / "records"
    records.mkdir()
    monkeypatch.setattr(launcher, "_browsers", {})
    monkeypatch.setattr(launcher, "_procs", {})
    monkeypatch.setattr(launcher, "_records_dir", lambda _home: records)
    monkeypatch.setattr(launcher, "_start_time", lambda pid: None)
    monkeypatch.setattr("browser.session_cloud.chromium_args", list)
    monkeypatch.setattr(rp, "_chrome_major_version", lambda *_a: None)


@contextlib.contextmanager
def _consenting_chromium_default():
    with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
         patch.object(browser_lightpanda, "using_lightpanda_engine", return_value=False), \
         patch.object(bs, "ensure_screen_for_headed_chromium", lambda: None), \
         patch("hermes_cli.browser_connect.detect_default_chromium", return_value="chrome"), \
         patch("hermes_cli.browser_connect.chromium_executable", return_value="/usr/bin/chrome"):
        yield


def _completed_copy(copy_dir: Path) -> Path:
    """What a finished snapshot of the fake browser leaves in ``copy_dir``."""
    (copy_dir / "Default").mkdir(parents=True, exist_ok=True)
    (copy_dir / "Default" / "Preferences").write_text("{}", encoding="utf-8")
    (copy_dir / bc._SNAPSHOT_DONE_MARKER).write_text("Default", encoding="utf-8")
    return copy_dir


def _cookie_db(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path)) as db, db:
        db.execute("create table cookies(value)")
        db.execute("insert into cookies values (?)", (value,))


def _held_pair(tmp_path):
    """A user cookie store and a copy store with different values, ready to be refreshed."""
    src, dst = tmp_path / "Cookies", tmp_path / "copy" / "Cookies"
    _cookie_db(src, "new")
    _cookie_db(dst, "old")
    return src, dst


def test_locked_destination_yields_to_the_call_budget(tmp_path):
    """The per-DB backup deadline (5s) cannot outlast the call's preparation budget: an exhausted
    budget aborts the backup as a preparation timeout, not a per-file reason, and leaves the held
    destination untouched; once released, a later launch still refreshes auth."""
    src, dst = _held_pair(tmp_path)
    with contextlib.closing(sqlite3.connect(dst)) as locked:
        locked.execute("begin exclusive")
        started = time.monotonic()
        with prep.budget(0.3), pytest.raises(prep.PreparationTimeout):
            bc._copy_auth_file(str(src), str(dst))
        assert time.monotonic() - started < bc._AUTH_BACKUP_DEADLINE_S
        assert locked.execute("select value from cookies").fetchone() == ("old",)
        locked.rollback()
    assert bc._copy_auth_file(str(src), str(dst)) is None
    with contextlib.closing(sqlite3.connect(dst)) as db:
        assert db.execute("select value from cookies").fetchone() == ("new",)


def test_held_cookie_merge_yields_to_the_call_budget(tmp_path, monkeypatch):
    """The merge's lock wait is a timeout once the call's budget is spent — not the "held store" reason that
    would send the user to quit a browser that is not running — and the held copy is left intact."""
    src, dst = _held_pair(tmp_path)
    monkeypatch.setattr(bc, "_AUTH_BACKUP_DEADLINE_S", 10.0)
    with contextlib.closing(sqlite3.connect(dst)) as locked:
        locked.execute("begin exclusive")
        started = time.monotonic()
        with prep.budget(0.3), pytest.raises(prep.PreparationTimeout):
            cookie_merge.merge_cookie_db(str(src), str(dst))
        assert time.monotonic() - started < 5
        locked.rollback()
    with contextlib.closing(sqlite3.connect(dst)) as db:
        assert db.execute("select value from cookies").fetchone() == ("old",)


def _profile(root: Path) -> Path:
    (root / "Default").mkdir(parents=True)
    (root / "Local State").write_text("{}", encoding="utf-8")
    (root / "Default" / "Bookmarks").write_text("{}", encoding="utf-8")
    _cookie_db(root / "Default" / "Cookies", "signed-in")
    return root


def test_spent_budget_aborts_a_first_copy_and_never_marks_it_complete(tmp_path, monkeypatch):
    """A copy that ran out of budget is torn: no done marker, so the next launch redoes it from scratch."""
    monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "home")
    source = _profile(tmp_path / "real")
    marker = tmp_path / "home" / "browser-profile" / "chrome@Default" / bc._SNAPSHOT_DONE_MARKER

    with prep.budget(deadline=time.monotonic() - 1), pytest.raises(prep.PreparationTimeout):
        bc.snapshot_real_profile("chrome", src=str(source))
    assert not marker.exists()

    dst, err = bc.snapshot_real_profile("chrome", src=str(source))
    assert err is None and marker.is_file()
    with contextlib.closing(sqlite3.connect(Path(dst) / "Default" / "Cookies")) as db:
        assert db.execute("select value from cookies").fetchone() == ("signed-in",)


def test_the_snapshot_copy_is_capped_even_without_a_call_budget(tmp_path, monkeypatch):
    """Nothing opens a budget outside ``browser_exec``: the snapshot still bounds its own copy."""
    monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "home")
    seen = []
    monkeypatch.setattr(bc, "_copy_profile_tree", lambda *a: seen.append(prep.remaining(1_000_000)))

    bc.snapshot_real_profile("chrome", src=str(_profile(tmp_path / "real")))

    assert len(seen) == 1 and 0 < seen[0] <= 60


@pytest.mark.usefixtures("isolated_launcher")
def test_a_snapshot_that_runs_out_of_budget_is_an_error_and_frees_the_lock():
    """The timeout surfaces as the call's error, marked as a budget timeout (never a reason to fall back to a
    fresh browser); the launch lock is released, so the next call is not queued behind the abandoned one."""
    with _consenting_chromium_default(), \
         patch("hermes_cli.browser_connect.snapshot_real_profile", side_effect=prep.PreparationTimeout("ran out")):
        cdp, err = rp.real_profile_cdp()
    assert cdp is None and err and "ran out" in err and isinstance(err, prep.TimedOutReason)

    with _consenting_chromium_default(), \
         patch("hermes_cli.browser_connect.snapshot_real_profile", return_value=(None, "boom")):
        cdp, err = rp.real_profile_cdp()
    assert cdp is None and err and "boom" in err and "already being prepared" not in err


def test_an_exhausted_budget_never_starts_preparing():
    with _consenting_chromium_default(), \
         patch("hermes_cli.browser_connect.detect_default_chromium") as detect, \
         prep.budget(deadline=time.monotonic() - 1):
        cdp, err = rp.real_profile_cdp()

    assert cdp is None and err and "timed out" in err
    detect.assert_not_called()


def test_the_lock_wait_spends_from_the_call_budget(monkeypatch):
    monkeypatch.setattr(rp, "_LOCK_TIMEOUT_S", 30.0)
    held = rp._home_lock()
    assert held.acquire(timeout=5)
    try:
        started = time.monotonic()
        with _consenting_chromium_default(), prep.budget(0.3):
            cdp, err = rp.real_profile_cdp()
        assert time.monotonic() - started < 10
    finally:
        held.release()
    # The call's budget, not the lock cap, ended the wait: a timeout (never a fallback), not contention.
    assert cdp is None and isinstance(err, prep.TimedOutReason) and "timed out" in err


def test_plain_lock_contention_is_not_a_budget_timeout(monkeypatch):
    monkeypatch.setattr(rp, "_LOCK_TIMEOUT_S", 0.2)
    held = rp._home_lock()
    assert held.acquire(timeout=5)
    try:
        with _consenting_chromium_default():
            cdp, err = rp.real_profile_cdp()
    finally:
        held.release()
    assert cdp is None and err and "already being prepared" in err
    assert not isinstance(err, prep.TimedOutReason)


@contextlib.contextmanager
def _started_wait(monkeypatch, tmp_path, copy_s):
    """Seconds the launcher waits for DevTools after a snapshot that took ``copy_s``; the real launcher
    runs, with only the spawn and the wait itself stood in."""
    copy_dir = _completed_copy(tmp_path / "copy")
    waits = []

    def fake_wait(proc, user_data_dir, deadline):
        waits.append(deadline - time.monotonic())
        return (41000, "/devtools/browser/x"), None

    def snapshot(browser, **_kwargs):
        time.sleep(copy_s)  # health: allow HX013 -- the copy's duration is the behaviour under test
        return str(copy_dir), None

    monkeypatch.setattr(launcher, "_spawn", lambda argv, env, udd: Mock(pid=2147483000))
    monkeypatch.setattr(launcher, "_wait_for_devtools", fake_wait)
    monkeypatch.setattr(bs, "build_browser_env", dict)
    with _consenting_chromium_default(), \
         patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
         patch("hermes_cli.browser_connect.snapshot_real_profile", side_effect=snapshot):
        yield waits


@pytest.mark.usefixtures("isolated_launcher")
def test_the_browser_start_wait_is_the_launch_cap_when_no_budget_is_open(monkeypatch, tmp_path):
    with _started_wait(monkeypatch, tmp_path, 0) as waits:
        cdp, err = rp.real_profile_cdp()

    assert err is None and cdp
    assert waits == [pytest.approx(rp._LAUNCH_TIMEOUT_S, abs=1)]


@pytest.mark.usefixtures("isolated_launcher")
def test_the_browser_start_wait_never_exceeds_what_the_call_has_left(monkeypatch, tmp_path):
    """A copy that consumed most of the budget leaves the start wait only the rest: the wait is read AFTER
    the copy, not when the launch was requested (which would still have granted ~the whole budget)."""
    with _started_wait(monkeypatch, tmp_path, 1.5) as waits, prep.budget(4.0):
        cdp, err = rp.real_profile_cdp()

    assert err is None and cdp
    assert len(waits) == 1 and 0 < waits[0] <= 2.5


@pytest.mark.usefixtures("isolated_launcher")
def test_a_snapshot_that_spent_the_budget_starts_no_browser(tmp_path):
    spawn = Mock(side_effect=AssertionError("a browser nobody waits for must not start"))

    def slow_snapshot(browser, **_kwargs):
        time.sleep(0.4)  # health: allow HX013 -- the delay is the behaviour under test: a snapshot that outlives the budget
        return str(tmp_path), None

    with _consenting_chromium_default(), \
         patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(tmp_path)), \
         patch("hermes_cli.browser_connect.snapshot_real_profile", side_effect=slow_snapshot), \
         patch.object(launcher, "_spawn", spawn), \
         prep.budget(0.2):
        cdp, err = rp.real_profile_cdp()

    assert cdp is None and err and "timed out" in err
    spawn.assert_not_called()


@pytest.mark.usefixtures("isolated_launcher")
def test_a_failure_reported_after_the_budget_ran_out_is_a_timeout():
    """A step that fails for its own reason after the budget is gone (a locked profile, an unreadable file)
    must not send the caller off to build a fallback browser the call has no time to drive."""
    def slow_failure(browser, **_kwargs):
        time.sleep(0.4)  # health: allow HX013 -- a failure that outlives the budget is the behaviour under test
        return None, "boom"

    with _consenting_chromium_default(), \
         patch("hermes_cli.browser_connect.snapshot_real_profile", side_effect=slow_failure), \
         prep.budget(0.2):
        cdp, err = rp.real_profile_cdp()

    assert cdp is None and isinstance(err, prep.TimedOutReason) and "timed out" in err


def _stub_exec(monkeypatch, run):
    monkeypatch.setattr(cli, "_find_cli", lambda: ["unused-cli"])
    monkeypatch.setattr(cli, "_base_subprocess_env", dict)
    monkeypatch.setattr(cli, "_workspace_dir", lambda _: None)
    monkeypatch.setattr(cli, "_read_browser_cfg", dict)
    monkeypatch.setattr(cli, "_attach_vault_supervisor", lambda env, task_id: None)
    monkeypatch.setattr(cli, "_run_cli_killing_process_group", run)


@pytest.mark.parametrize("phase", ["remaining", "expired"])
def test_browser_exec_preparation_consumes_operation_budget(monkeypatch, phase):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "ok", ""))
    _stub_exec(monkeypatch, run)
    monkeypatch.setattr(cli, "_MIN_TIMEOUT_S", 1)
    timeout_s = 60 if phase == "remaining" else 1  # room for a cold first import on a busy machine
    seen = {}

    def prepare(env, session, task_id, local, **_route):
        seen["budget"] = prep.remaining(1000)  # routing sees the call's budget
        time.sleep(1.3 if phase == "expired" else 1.0)  # health: allow HX013 -- routing time spent from the call's budget is the behaviour under test

    monkeypatch.setattr(cli, "_route_backend", prepare)
    result = json.loads(registry.get_entry("browser_exec").handler({"code": "print(1)", "timeout_s": timeout_s}))

    assert seen["budget"] <= timeout_s
    if phase == "remaining":
        assert result["success"]
        # Preparation spent part of the budget; the harness gets only what is left.
        assert 0 < run.call_args.args[3] <= timeout_s - 1
    else:
        assert "did not run" in result["error"] and "timed out" in result["error"]
        assert "may already have taken effect" not in result["error"]  # the script never started
        run.assert_not_called()


def test_a_script_that_times_out_after_starting_keeps_the_action_warning(monkeypatch):
    _stub_exec(monkeypatch, Mock(side_effect=subprocess.TimeoutExpired("unused-cli", 1)))
    monkeypatch.setattr(cli, "_route_backend", lambda *a, **k: None)

    result = json.loads(cli.browser_exec("print(1)", timeout_s=60))

    assert "timed out after 60s" in result["error"] and "may already have taken effect" in result["error"]


def test_browser_exec_leaves_the_budget_closed_after_routing(monkeypatch):
    """The budget is scoped to routing: later calls on the same thread start from a clean slate."""
    _stub_exec(monkeypatch, Mock(return_value=subprocess.CompletedProcess([], 0, "ok", "")))
    monkeypatch.setattr(cli, "_route_backend", lambda *a, **k: None)

    cli.browser_exec("print(1)", timeout_s=60)

    assert prep.remaining(1_000_000) == 1_000_000


@pytest.mark.usefixtures("isolated_launcher")
def test_a_budget_timeout_is_a_retryable_refusal_not_a_signed_out_fallback(tmp_path, monkeypatch):
    """A first call whose ``timeout_s`` the profile copy outlasts is refused with a retry hint. It launches no
    browser, publishes no fresh session and records no fallback, so a later call with room still reaches the
    REAL profile instead of staying signed out for the rest of the task."""
    copy_dir = _completed_copy(tmp_path / "copy")
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "ok", ""))
    _stub_exec(monkeypatch, run)
    monkeypatch.setattr(cli, "_MIN_TIMEOUT_S", 1)
    monkeypatch.setattr(cli, "_real_profile_fallback", {})
    monkeypatch.setattr(cli, "_real_profile_note_delivered", set())
    monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: "")
    monkeypatch.setattr("browser.session_cdp.get_cdp_override_raw", lambda: "")
    monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: None)
    monkeypatch.setattr(bs, "_active_sessions", {})
    fresh_browser = Mock(side_effect=AssertionError("a fallback browser must not be built"))
    monkeypatch.setattr(bs, "_create_chromium_session", fresh_browser)
    spawns = []

    class FakeChrome:
        pid = 2147483000

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    def fake_spawn(argv, env, user_data_dir):
        spawns.append(argv[0])
        (copy_dir / "DevToolsActivePort").write_text("41000\n/devtools/browser/x\n", encoding="utf-8")
        return FakeChrome()

    copy_s = [1.5]

    def snapshot(browser, **_kwargs):
        time.sleep(copy_s[0])  # health: allow HX013 -- a copy that outlasts the call's timeout_s is the behaviour under test
        return str(copy_dir), None

    with _consenting_chromium_default(), \
         patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
         patch("hermes_cli.browser_connect.snapshot_real_profile", side_effect=snapshot), \
         patch.object(launcher, "_spawn", side_effect=fake_spawn), \
         patch.object(bs_cloud, "is_headed_mode", return_value=False):
        refused = json.loads(cli.browser_exec("print(1)", timeout_s=1))

        assert "timed out" in refused["error"] and "timeout_s" in refused["error"]
        assert spawns == []
        fresh_browser.assert_not_called()
        assert bs._active_sessions == {} and cli._real_profile_fallback == {}
        run.assert_not_called()

        copy_s[0] = 0
        retried = json.loads(cli.browser_exec("print(1)", timeout_s=300))

    assert retried["success"] and "real_profile_unavailable" not in retried
    assert run.call_args.args[2]["BU_CDP_WS"] == "ws://127.0.0.1:41000/devtools/browser/x"
    assert len(spawns) == 1 and cli._real_profile_fallback == {}


@pytest.mark.parametrize("failure, falls_back", [(prep.TimedOutReason("timed out"), False), ("snapshot boom", True)])
def test_only_a_non_timeout_real_profile_failure_falls_back_in_the_session_layer(monkeypatch, failure, falls_back):
    monkeypatch.setattr("browser.session_real_profile.real_profile_cdp", lambda: (None, failure))
    fresh = Mock(return_value={"cdp_url": "ws://fresh", "features": {"local": True}})
    monkeypatch.setattr(bs, "_create_chromium_session", fresh)
    monkeypatch.setattr(browser_lightpanda, "using_lightpanda_engine", lambda: False)

    if falls_back:
        info = bs._create_local_session("k")
        assert "real_profile_unavailable" in info
    else:
        with pytest.raises(prep.PreparationTimeout):
            bs._create_local_session("k")
        fresh.assert_not_called()


def test_a_budget_timeout_under_a_failed_cloud_provider_builds_no_fallback(monkeypatch):
    monkeypatch.setattr("browser.session_real_profile.real_profile_cdp",
                        lambda: (None, prep.TimedOutReason("timed out")))
    fresh = Mock()
    monkeypatch.setattr(bs, "_create_chromium_session", fresh)
    monkeypatch.setattr(browser_lightpanda, "using_lightpanda_engine", lambda: False)
    provider = Mock()
    provider.create_session.side_effect = RuntimeError("quota")

    with pytest.raises(prep.PreparationTimeout):
        bs._create_cloud_session_or_fallback("k", provider)
    fresh.assert_not_called()


# --- A budget that ends at the launcher's wait, or in the cookie check, is a timeout, never a fallback --------

def _cookie_store(copy_dir: Path, unexpired: int) -> None:
    """``Default/Network/Cookies`` of a copy holding ``unexpired`` persistent cookies (Chromium epoch microseconds)."""
    store = copy_dir / "Default" / "Network" / "Cookies"
    store.parent.mkdir(parents=True, exist_ok=True)
    expires = int((time.time() + rp._CHROME_EPOCH_OFFSET_S + 86_400) * 1_000_000)
    with contextlib.closing(sqlite3.connect(store)) as db, db:
        db.execute("create table cookies(expires_utc)")
        db.executemany("insert into cookies values (?)", [(expires,)] * unexpired)


class _CopyBrowser:
    """The copy-browser stand-in: its DevTools wait and its cookie jar answer as the test sets them."""

    pid = 2147483000

    def __init__(self):
        self.devtools_answers = True  # False: the wait runs to its deadline and finds nothing
        self.jar_answers = True  # False: the cookie query times out
        self.spawns = 0
        self.terminated: list = []

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0


@pytest.fixture
def copy_browser(tmp_path, monkeypatch, isolated_launcher):
    """A consenting real-profile launch whose copy holds 10 cookies, run through the real launcher with only the
    spawn, the DevTools wait, the termination and the cookie query stood in; a fresh browser must never be built."""
    fake = _CopyBrowser()
    copy_dir = _completed_copy(tmp_path / "copy")
    _cookie_store(copy_dir, 10)

    def spawn(argv, env, user_data_dir):
        fake.spawns += 1
        return fake

    def wait_for_devtools(proc, user_data_dir, deadline):
        if fake.devtools_answers:
            return (41000, "/devtools/browser/x"), None
        time.sleep(max(0.0, deadline - time.monotonic()) + 0.05)  # health: allow HX013 -- the wait running to its deadline is the behaviour under test
        return None, "Chromium did not expose its DevTools endpoint"

    def connect(url, **kwargs):
        cdp = MagicMock()
        cdp.__enter__.return_value = cdp
        cdp.__exit__.return_value = False

        def recv(timeout=None):
            if fake.jar_answers:
                return json.dumps({"id": 1, "result": {"cookies": [{}] * 10}})
            time.sleep(timeout + 0.05)  # health: allow HX013 -- a cookie query outlasting its wait is the behaviour under test
            raise TimeoutError("recv timed out")

        cdp.recv = recv
        return cdp

    monkeypatch.setattr(launcher, "_spawn", spawn)
    monkeypatch.setattr(launcher, "_wait_for_devtools", wait_for_devtools)
    monkeypatch.setattr(launcher, "_terminate", lambda pid, start_time, proc: fake.terminated.append(pid))
    monkeypatch.setattr("websockets.sync.client.connect", connect)
    monkeypatch.setattr(bs, "build_browser_env", dict)
    monkeypatch.setattr(bs, "_create_chromium_session",
                        Mock(side_effect=AssertionError("a fallback browser must not be built")))
    with _consenting_chromium_default(), \
         patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
         patch("hermes_cli.browser_connect.snapshot_real_profile", return_value=(str(copy_dir), None)), \
         patch.object(bs_cloud, "is_headed_mode", return_value=False):
        yield fake


@pytest.mark.parametrize("answers", ["devtools_answers", "jar_answers"])
def test_a_budget_spent_waiting_on_the_copy_browser_is_a_retryable_timeout(copy_browser, answers):
    """The call's budget ends while the launched copy waits for its DevTools endpoint, or while its cookie jar is
    checked: ordinary-looking errors at that boundary. The session layer gets the typed timeout (no fallback
    browser), the half-started browser is stopped and never published, and a retry with room reaches the real
    profile."""
    setattr(copy_browser, answers, False)
    with prep.budget(0.6), pytest.raises(prep.PreparationTimeout):
        bs._create_local_session("k")

    assert copy_browser.spawns == 1 and copy_browser.terminated == [copy_browser.pid]
    assert launcher.get_browser(rp.real_profile_key()) is None

    setattr(copy_browser, answers, True)
    info = bs._create_local_session("k")

    assert info["features"] == {"local": True, "real_profile": True} and "real_profile_unavailable" not in info
    assert copy_browser.spawns == 2
    assert launcher.get_browser(rp.real_profile_key()) is not None


def test_a_cookie_query_that_times_out_outside_a_budget_still_accepts_the_browser(copy_browser):
    """Without a spent budget, an unanswered cookie query stays "could not ask": the browser is kept."""
    copy_browser.jar_answers = False
    with patch.object(rp, "_JAR_QUERY_TIMEOUT_S", 0.2):
        cdp, err = rp.real_profile_cdp()

    assert err is None and cdp == "ws://127.0.0.1:41000/devtools/browser/x"
    assert copy_browser.terminated == []


def test_the_cookie_count_follows_the_snapshot_and_spends_from_the_budget(tmp_path):
    _cookie_store(tmp_path, 3)
    assert rp._snapshot_cookie_rows(str(tmp_path)) == 3
    with prep.budget(deadline=time.monotonic() - 1), pytest.raises(prep.PreparationTimeout):
        rp._snapshot_cookie_rows(str(tmp_path))


# --- A held copy is the launcher's concern (supersedes the snapshot's own in-use guard) -----------------------

_SLEEPER = [getattr(sys, "_base_executable", sys.executable), "-c", "import time; time.sleep(60)"]


@pytest.mark.platforms("posix")  # SingletonLock is a host-pid symlink only on POSIX
@pytest.mark.usefixtures("isolated_launcher")
def test_a_live_unresponsive_holder_is_never_overlaid(tmp_path, monkeypatch):
    """A browser still on the copy whose endpoint answers nothing (lost metadata, recycled port) is waited
    for, then refused: the snapshot never rewrites the databases under it."""
    monkeypatch.setattr(launcher, "_UNRESPONSIVE_WAIT_S", 0.3)
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "Local State").write_text("do not overwrite", encoding="utf-8")
    holder = subprocess.Popen([*_SLEEPER, f"--user-data-dir={copy}"])
    try:
        (copy / "SingletonLock").symlink_to(f"{socket.gethostname()}-{holder.pid}")
        snapshot = Mock(return_value=(str(copy), None))
        with _consenting_chromium_default(), \
             patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy)), \
             patch("hermes_cli.browser_connect.snapshot_real_profile", snapshot), \
             patch.object(launcher, "_spawn", Mock(side_effect=AssertionError("must not launch over a holder"))):
            cdp, err = rp.real_profile_cdp()
    finally:
        holder.kill()
        holder.wait(timeout=30)

    assert cdp is None and err and "not responding" in err
    snapshot.assert_not_called()
    assert (copy / "Local State").read_text(encoding="utf-8-sig") == "do not overwrite"


@pytest.mark.platforms("posix")  # zombies and SingletonLock host-pid symlinks are POSIX-only
@pytest.mark.usefixtures("isolated_launcher")
def test_unreaped_exited_holder_does_not_hold_the_copy(tmp_path):
    """A browser killed by a relaunch stays a zombie while its parent (the gateway) has not reaped it.
    ``pid_exists`` still counts it, yet it cannot own the copy: refusing here would block every later
    launch until the gateway restarts."""
    import psutil

    from tests.waiting import wait_until

    copy = tmp_path / "brave"
    copy.mkdir()
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        wait_until(lambda: psutil.Process(child.pid).status() == psutil.STATUS_ZOMBIE,
                   what="the child to become a zombie")
        (copy / "SingletonLock").symlink_to(f"{socket.gethostname()}-{child.pid}")
        assert launcher._live_local_holder(str(copy)) is None

        snapshot = Mock(return_value=(None, "boom"))
        with _consenting_chromium_default(), \
             patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy)), \
             patch("hermes_cli.browser_connect.snapshot_real_profile", snapshot):
            cdp, err = rp.real_profile_cdp()
    finally:
        child.wait(timeout=5)

    snapshot.assert_called_once()  # the launch went ahead to its snapshot step
    assert cdp is None and err and "boom" in err
