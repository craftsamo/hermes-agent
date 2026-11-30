"""Tests for browser.real_profile_binary (real-profile launch executable override).

Native behavior: the snapshot is launched with the detected default browser's own
binary (``chromium_executable``). On macOS that binary lives in the same app
bundle as the user's everyday browser, and LaunchServices treats every process
out of one bundle as ONE app: while the headless snapshot browser is alive, a
Dock / Spotlight / ``open`` launch of the bundle only activates it, so the
everyday browser cannot be opened. The override points the launch at a clone of
the bundle at another path instead.

Invariants under test:
- override set + executable -> that path is launched, native resolver ignored
- override set + not executable / missing -> FAIL CLOSED (error), never the real bundle
- override unset -> native chromium_executable, byte-for-byte
- the bad-override check happens BEFORE the snapshot (no cookies copied)
"""
import stat
from unittest.mock import Mock, patch

import pytest

from tools import browser_launcher as launcher
from tools import browser_session_cloud as bs_cloud
from tools import browser_session_real_profile as rp


def _make_exec(path):
    path.write_text("#!/bin/sh\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


class TestRealProfileExecutable:
    def test_override_wins_over_native(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc

        clone = _make_exec(tmp_path / "Brave Agent")
        monkeypatch.setattr(bc, "_browser_setting", lambda key: clone if key == "real_profile_binary" else None)
        monkeypatch.setattr(bc, "chromium_executable", lambda *a, **k: "/Applications/Real.app/Contents/MacOS/Real")

        assert bc.real_profile_executable("brave") == (clone, None)

    def test_override_expands_user(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc

        clone = _make_exec(tmp_path / "Brave Agent")
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(bc, "_browser_setting", lambda key: "~/Brave Agent" if key == "real_profile_binary" else None)

        assert bc.real_profile_executable("brave") == (clone, None)

    def test_missing_override_fails_closed(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc

        missing = str(tmp_path / "gone")
        monkeypatch.setattr(bc, "_browser_setting", lambda key: missing if key == "real_profile_binary" else None)
        monkeypatch.setattr(bc, "chromium_executable", lambda *a, **k: "/Applications/Real.app/Contents/MacOS/Real")

        path, err = bc.real_profile_executable("brave")
        assert path is None
        assert err and "real_profile_binary" in err and missing in err

    def test_non_executable_override_fails_closed(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc

        plain = tmp_path / "not-a-binary"
        plain.write_text("")
        plain.chmod(stat.S_IRUSR | stat.S_IWUSR)
        monkeypatch.setattr(bc, "_browser_setting", lambda key: str(plain) if key == "real_profile_binary" else None)

        path, err = bc.real_profile_executable("brave")
        assert path is None
        assert err and "real_profile_binary" in err

    def test_relative_override_fails_closed(self, tmp_path, monkeypatch):
        """The gateway and the CLI run from different working directories: a relative path would name
        different files, so it is refused even when it resolves from the current one."""
        import hermes_cli.browser_connect as bc

        _make_exec(tmp_path / "Brave Agent")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(bc, "_browser_setting", lambda key: "Brave Agent" if key == "real_profile_binary" else None)
        monkeypatch.setattr(bc, "chromium_executable", lambda *a, **k: "/Applications/Real.app/Contents/MacOS/Real")

        path, err = bc.real_profile_executable("brave")
        assert path is None
        assert err and "real_profile_binary" in err and "absolute" in err

    def test_unset_keeps_native_resolver(self, monkeypatch):
        import hermes_cli.browser_connect as bc

        monkeypatch.setattr(bc, "_browser_setting", lambda key: None)
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: f"/native/{browser}")

        assert bc.real_profile_executable("chrome") == ("/native/chrome", None)

    def test_blank_override_keeps_native_resolver(self, monkeypatch):
        import hermes_cli.browser_connect as bc

        monkeypatch.setattr(bc, "_browser_setting", lambda key: "   " if key == "real_profile_binary" else None)
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: f"/native/{browser}")

        assert bc.real_profile_executable("chrome") == ("/native/chrome", None)

    def test_default_config_ships_the_key_empty(self):
        from hermes_cli.config_defaults import DEFAULT_CONFIG

        assert DEFAULT_CONFIG["browser"]["real_profile_binary"] == ""


class TestRealProfileCdpUsesOverride:
    @pytest.fixture(autouse=True)
    def _isolated_launcher(self, tmp_path, monkeypatch):
        records = tmp_path / "records"
        records.mkdir()
        monkeypatch.setattr(launcher, "_browsers", {})
        monkeypatch.setattr(launcher, "_procs", {})
        monkeypatch.setattr(launcher, "_records_dir", lambda _home: records)
        monkeypatch.setattr(launcher, "_start_time", lambda pid: None)
        monkeypatch.setattr("tools.browser_session_cloud.chromium_args", list)
        monkeypatch.setattr(rp, "_chrome_major_version", lambda binary: None)

    def _resolve(self, copy_dir, override, spawned, snapshot):
        class FakeChrome:
            pid = 2147483000

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

        def fake_spawn(argv, env, user_data_dir):
            spawned.append(argv[0])
            (copy_dir / "DevToolsActivePort").write_text("41000\n/devtools/browser/x\n", encoding="utf-8")
            return FakeChrome()

        with patch.object(bs_cloud, "use_real_profile", return_value=True), \
             patch("hermes_cli.browser_connect.detect_default_chromium", return_value="brave"), \
             patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
             patch("hermes_cli.browser_connect.snapshot_real_profile", snapshot), \
             patch("hermes_cli.browser_connect._browser_setting",
                   side_effect=lambda key: override if key == "real_profile_binary" else None), \
             patch("hermes_cli.browser_connect.chromium_executable",
                   return_value="/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"), \
             patch.object(launcher, "_spawn", side_effect=fake_spawn), \
             patch.object(bs_cloud, "is_headed_mode", return_value=False):
            return rp.real_profile_cdp()

    def test_launch_uses_override_binary(self, tmp_path):
        copy_dir = tmp_path / "copy"
        copy_dir.mkdir()
        clone = _make_exec(tmp_path / "Brave Agent")
        spawned: list = []

        cdp, err = self._resolve(copy_dir, clone, spawned, Mock(return_value=(str(copy_dir), None)))

        assert (cdp, err) == ("ws://127.0.0.1:41000/devtools/browser/x", None)
        assert spawned == [clone], "the clone must be launched, never the real bundle"

    def test_unset_override_launches_the_detected_binary(self, tmp_path):
        copy_dir = tmp_path / "copy"
        copy_dir.mkdir()
        spawned: list = []

        cdp, err = self._resolve(copy_dir, None, spawned, Mock(return_value=(str(copy_dir), None)))

        assert err is None and cdp
        assert spawned == ["/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"]

    def test_bad_override_fails_closed_before_snapshot(self, tmp_path):
        copy_dir = tmp_path / "copy"
        copy_dir.mkdir()
        snapshot = Mock(return_value=(str(copy_dir), None))
        spawned: list = []

        cdp, err = self._resolve(copy_dir, str(tmp_path / "gone"), spawned, snapshot)

        assert cdp is None
        assert err and "real_profile_binary" in err
        snapshot.assert_not_called()
        assert spawned == []
        assert launcher.get_browser(rp.real_profile_key()) is None
