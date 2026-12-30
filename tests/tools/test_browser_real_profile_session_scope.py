"""The real-profile browser is scoped per hermes home.

A multiplex gateway with resident specialist sessions runs several profiles in one process (or several
processes sharing one machine), each with its OWN profile copy. Once they shared one attach-daemon name
(``hermes-real-profile``): the second profile saw the first one's daemon answer for a foreign data dir,
closed it (cutting the first off from its own browser), re-snapshotted its own copy, and left a daemon
holding a dead CDP port behind (reproduced 2026-09-09, assistant vs. marketer resident sessions).

The launcher-based stack has no attach daemon, and scopes by construction: the launcher key
(``hermes-real-profile@<home key>``), the launch lock, the copy dir and the consent-off teardown all follow
the CURRENT home, including the context-local override a multiplexed turn runs under. These tests pin that
property, which supersedes the old per-home daemon name.
"""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import hermes_constants
from browser import launcher
from browser import lightpanda as browser_lightpanda
from browser import session as bs
from browser import session_cloud as bs_cloud
from browser import session_real_profile as rp


@pytest.fixture(autouse=True)
def _no_served_browser_and_a_fake_users_browser(tmp_path, monkeypatch):
    source = tmp_path / "users-browser"
    (source / "Default").mkdir(parents=True)
    monkeypatch.setattr(rp, "_running", {})
    monkeypatch.setattr("hermes_cli.browser_connect.real_profile_data_dir", lambda *_a, **_k: str(source))


@pytest.fixture
def homes(tmp_path):
    """Two profile homes under one ``profiles/`` root plus the default home, all fake."""
    root = tmp_path / "hermes"
    made = {"default": root, "assistant": root / "profiles" / "assistant",
            "marketer": root / "profiles" / "marketer", "custom": tmp_path / "elsewhere"}
    for home in made.values():
        home.mkdir(parents=True)
    return made


@contextmanager
def _under(home):
    """Run as the multiplex gateway scopes a turn: with the context-local home override."""
    token = hermes_constants.set_hermes_home_override(home)
    try:
        yield
    finally:
        hermes_constants.reset_hermes_home_override(token)


def _key(home):
    with _under(home):
        return rp.real_profile_key()


def _consent(value):
    return patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": value})


def test_key_is_per_hermes_home(homes):
    keys = {name: _key(home) for name, home in homes.items()}

    assert len(set(keys.values())) == len(keys)
    for key in keys.values():
        assert key.startswith("hermes-real-profile@")
    assert keys["assistant"] == f"hermes-real-profile@{hermes_constants.hermes_home_key(homes['assistant'])}"


def test_key_follows_context_override_not_the_environment(homes, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(homes["assistant"]))
    with _under(homes["marketer"]):
        assert rp.real_profile_key() == _key(homes["marketer"])
    assert rp.real_profile_key() == _key(homes["assistant"])


def test_launch_lock_is_per_hermes_home(homes):
    with _under(homes["assistant"]):
        assistant, again = rp._home_lock(), rp._home_lock()
    with _under(homes["marketer"]):
        marketer = rp._home_lock()

    assert assistant is again
    assert assistant is not marketer


def test_each_profile_launches_its_own_browser_on_its_own_copy(homes, monkeypatch):
    """A cold launch under one home never reuses another home's key or copy dir."""
    launches = []

    def fake_launch(key, **kw):
        launches.append((key, kw["user_data_dir"]))
        copy = Path(kw["user_data_dir"])  # what the skipped prepare step leaves behind
        (copy / "Default").mkdir(parents=True)
        (copy / "Default" / "Preferences").write_text("{}", encoding="utf-8")
        (copy / ".hermes-snapshot-complete").write_text("Default", encoding="utf-8")
        return SimpleNamespace(cdp_url=f"ws://127.0.0.1:41000/devtools/browser/{len(launches)}",
                               http_url="http://127.0.0.1:41000", user_data_dir=kw["user_data_dir"]), None

    monkeypatch.setattr(launcher, "launch_chromium", fake_launch)
    monkeypatch.setattr(launcher, "get_browser", lambda key: None)
    monkeypatch.setattr(bs, "ensure_screen_for_headed_chromium", lambda: None)
    monkeypatch.setattr(bs, "build_browser_env", dict)
    monkeypatch.setattr(rp, "_chrome_major_version", lambda *_a: None)
    results = {}
    with _consent(True), \
         patch.object(browser_lightpanda, "using_lightpanda_engine", return_value=False), \
         patch("hermes_cli.browser_connect.detect_default_chromium", return_value="brave"), \
         patch("hermes_cli.browser_connect.chromium_executable", return_value="/usr/bin/brave"):
        for name in ("assistant", "marketer"):
            with _under(homes[name]):
                results[name] = rp.real_profile_cdp()

    assert [err for _cdp, err in results.values()] == [None, None]
    assert results["assistant"][0] != results["marketer"][0]
    (key_a, copy_a), (key_b, copy_b) = launches
    assert key_a == _key(homes["assistant"]) and key_b == _key(homes["marketer"])
    assert copy_a == str(homes["assistant"] / "browser-profile" / "brave@Default")
    assert copy_b == str(homes["marketer"] / "browser-profile" / "brave@Default")


def test_a_running_browser_is_served_only_to_its_own_profile(homes, monkeypatch):
    """A browser registered under one home's key is that home's cache hit; another home does not get it."""
    url = "ws://127.0.0.1:59612/devtools/browser/a"
    running = {_key(homes["assistant"]): SimpleNamespace(cdp_url=url)}
    rp._running[_key(homes["assistant"])] = rp.ServedProfile(url, (None, None), ("brave", "Default"))
    monkeypatch.setattr(launcher, "get_browser", lambda key: running.get(key))
    with _consent(True), \
         patch.object(browser_lightpanda, "using_lightpanda_engine", return_value=False), \
         patch("hermes_cli.browser_connect.detect_default_chromium", return_value=None):
        with _under(homes["assistant"]):
            assert rp.real_profile_cdp() == (url, None)
        with _under(homes["marketer"]):
            cdp, err = rp.real_profile_cdp()

    assert cdp is None and err and "not a supported Chromium browser" in err  # reached its own cold path


def test_consent_off_stops_and_cleans_only_its_own_profile(homes):
    """Turning consent off for one profile stops that profile's browser and deletes that profile's copies,
    never another profile's."""
    for name in ("assistant", "marketer"):
        store = homes[name] / "browser-profile" / "brave" / "Default"
        store.mkdir(parents=True)
        (store / "Cookies").write_text("secret", encoding="utf-8")
    stopped = []
    with _consent(False), \
         patch.object(launcher, "stop_browser", side_effect=stopped.append), \
         _under(homes["assistant"]):
        assert rp.real_profile_cdp() == (None, None)

    assert stopped == [_key(homes["assistant"])]
    assert not (homes["assistant"] / "browser-profile").exists()
    assert (homes["marketer"] / "browser-profile" / "brave" / "Default" / "Cookies").is_file()
