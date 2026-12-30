"""The real-profile copy must not restore the previous run's tabs.

The profile copy is long-lived and reused by every launch, so Chromium's ordinary
session restore replays the last run's tabs into the new browser. Measured on Brave
152 headless, they come back after a graceful SIGTERM (``exit_type`` = ``Normal``)
exactly as they do after a SIGKILL, so the exit kind is not the lever —
``<profile>/Sessions`` is. Left alone it compounds across relaunches: an assistant
profile reached 128 pages / 79 workers / 7.5 GB RSS, at which point ``Runtime.evaluate``
timed out behind the renderer load and the browser was too busy to answer SIGTERM.
"""
import sqlite3
from contextlib import closing
from unittest.mock import Mock, patch

import pytest

from browser import launcher
from browser import session_cloud as bs_cloud
from browser import session_real_profile as rp


@pytest.fixture(autouse=True)
def _isolated_launcher(tmp_path_factory, monkeypatch):
    records = tmp_path_factory.mktemp("records")
    source = tmp_path_factory.mktemp("users-browser")
    (source / "Default").mkdir()
    monkeypatch.setattr(launcher, "_browsers", {})
    monkeypatch.setattr(launcher, "_procs", {})
    monkeypatch.setattr(rp, "_running", {})
    monkeypatch.setattr(launcher, "_records_dir", lambda _home: records)
    monkeypatch.setattr(launcher, "_start_time", lambda pid: None)
    monkeypatch.setattr("browser.session_cloud.chromium_args", list)
    monkeypatch.setattr("hermes_cli.browser_connect.real_profile_data_dir", lambda *_a, **_k: str(source))
    monkeypatch.setattr(rp, "_chrome_major_version", lambda *_a: None)


def _seed_profile_copy(root):
    """A copy that looks like a used Chromium profile: tab state + auth state."""
    default = root / "Default"
    (default / "Sessions").mkdir(parents=True)
    (default / "Sessions" / "Session_13433593351078273").write_bytes(b"SNSS-tab-state")
    (default / "Sessions" / "Tabs_13433593352388094").write_bytes(b"SNSS-tab-state")
    (default / "Sessions_Encrypted").mkdir()
    (default / "Sessions_Encrypted" / "Tabs_13433593352388094").write_bytes(b"encrypted-tab-state")
    (default / "IndexedDB" / "https_web.whatsapp.com_0.indexeddb.leveldb").mkdir(parents=True)
    (default / "Cookies").write_bytes(b"cookie-db")
    (default / "Login Data").write_bytes(b"login-db")
    (root / "Local State").write_text("{}", encoding="utf-8")
    (root / ".hermes-snapshot-complete").write_text("Default", encoding="utf-8")
    return default


class TestPurgeSessionRestoreState:
    def test_removes_tab_state_but_keeps_auth(self, tmp_path):
        default = _seed_profile_copy(tmp_path)

        rp._purge_session_restore_state(str(tmp_path))

        assert not (default / "Sessions").exists() and not (default / "Sessions_Encrypted").exists()
        # Logins must survive: cookies, passwords, and site-side sessions (WhatsApp
        # Web keeps its linked device in IndexedDB, not in a cookie).
        assert (default / "Cookies").read_bytes() == b"cookie-db"
        assert (default / "Login Data").read_bytes() == b"login-db"
        assert (default / "IndexedDB" / "https_web.whatsapp.com_0.indexeddb.leveldb").is_dir()
        assert (tmp_path / "Local State").exists()

    def test_covers_every_profile_directory_in_the_copy(self, tmp_path):
        """The copy normally carries only ``Default``, but a pin can land elsewhere."""
        for name in ("Default", "Profile 12"):
            (tmp_path / name / "Sessions").mkdir(parents=True)
            (tmp_path / name / "Sessions" / "Tabs_1").write_bytes(b"x")

        rp._purge_session_restore_state(str(tmp_path))

        assert not (tmp_path / "Default" / "Sessions").exists()
        assert not (tmp_path / "Profile 12" / "Sessions").exists()

    def test_a_linked_profile_directory_is_not_followed(self, tmp_path):
        """What a link leads to is not the copy's: it can be the owner's own profile, with their real tabs."""
        owners = _seed_profile_copy(tmp_path / "owner")
        copy = tmp_path / "copy"
        copy.mkdir()
        (copy / "Default").symlink_to(owners, target_is_directory=True)

        rp._purge_session_restore_state(str(copy))

        assert len(list((owners / "Sessions").iterdir())) == 2

    def test_is_best_effort_and_never_raises(self, tmp_path):
        # Nothing to purge, and a copy_dir that does not exist at all: a launch must
        # not be blocked by this bookkeeping.
        rp._purge_session_restore_state(str(tmp_path))
        rp._purge_session_restore_state(str(tmp_path / "missing"))


class TestLaunchPurgesBeforeStartingChrome:
    def _resolve(self, copy_dir, snapshot, spawn):
        with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
             patch("hermes_cli.browser_connect.detect_default_chromium", return_value="chrome"), \
             patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
             patch("hermes_cli.browser_connect.snapshot_real_profile", snapshot), \
             patch("hermes_cli.browser_connect.chromium_executable", return_value="/usr/bin/chrome"), \
             patch.object(launcher, "_spawn", side_effect=spawn), \
             patch.object(bs_cloud, "is_headed_mode", return_value=False):
            return rp.real_profile_cdp()

    def test_sessions_are_gone_by_the_time_chrome_starts(self, tmp_path):
        """Ordering matters: purging after launch would let Chromium restore first."""
        default = _seed_profile_copy(tmp_path)
        seen = {}

        class FakeChrome:
            pid = 2147483000

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

        def fake_spawn(argv, env, user_data_dir):
            seen["sessions_existed_at_launch"] = (default / "Sessions").exists()
            (tmp_path / "DevToolsActivePort").write_text("41000\n/devtools/browser/x\n", encoding="utf-8")
            return FakeChrome()

        cdp, err = self._resolve(tmp_path, Mock(return_value=(str(tmp_path), None)), fake_spawn)

        assert err is None and cdp == "ws://127.0.0.1:41000/devtools/browser/x"
        assert seen["sessions_existed_at_launch"] is False
        assert (default / "Cookies").exists()  # the launch kept the login state

    def test_attaching_to_a_live_browser_leaves_its_tab_state(self, tmp_path, monkeypatch):
        default = _seed_profile_copy(tmp_path)
        live = launcher._make_browser(rp.real_profile_key(), 41000, "/devtools/browser/x", pid=None,
                                      start_time=None, user_data_dir=str(tmp_path), owned=False,
                                      ephemeral=False, home_key="home")
        monkeypatch.setattr(launcher, "_attach_local", lambda *_a: (live, None))
        snapshot = Mock(side_effect=AssertionError("must not snapshot under a live browser"))

        cdp, err = self._resolve(tmp_path, snapshot, Mock(side_effect=AssertionError("must not launch")))

        assert err is None and cdp == live.cdp_url
        assert (default / "Sessions" / "Session_13433593351078273").is_file()

    def test_a_failed_snapshot_launches_nothing_and_leaves_the_tabs(self, tmp_path):
        """The purge belongs to a launch that goes ahead: a refused snapshot starts no browser."""
        default = _seed_profile_copy(tmp_path)
        spawn = Mock(side_effect=AssertionError("must not launch"))

        cdp, err = self._resolve(tmp_path, Mock(return_value=(None, "boom")), spawn)

        assert cdp is None and err and "boom" in err
        assert (default / "Sessions").is_dir()
        spawn.assert_not_called()


class TestSnapshotDoesNotCopyTabState:
    def test_first_snapshot_leaves_the_users_open_tabs_behind(self, tmp_path, monkeypatch):
        """The owner's open tabs are their browsing, not auth — never copy them in."""
        import hermes_cli.browser_connect as bc
        user = tmp_path / "user"
        default = _seed_profile_copy(user)
        (default / "Cookies").unlink()
        with closing(sqlite3.connect(default / "Cookies")) as conn, conn:  # the snapshot backs the cookie DB up
            conn.execute("create table cookies(value)")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "home")

        _dst, err = bc.snapshot_real_profile("chrome", src=str(user))

        assert err is None
        copy = tmp_path / "home" / "browser-profile" / "chrome@Default" / "Default"
        assert not (copy / "Sessions").exists() and not (copy / "Sessions_Encrypted").exists()
        assert (copy / "Cookies").is_file()
        assert (default / "Sessions").is_dir()  # the source is never touched
