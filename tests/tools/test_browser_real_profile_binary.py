"""Tests for browser.real_profile_binary (real-profile launch executable override).

Native behavior: the snapshot is launched with the chosen browser's own
binary (``chromium_executable``). On macOS that binary lives in the same app
bundle as the user's everyday browser, and LaunchServices treats every process
out of one bundle as ONE app: while the headless snapshot browser is alive, a
Dock / Spotlight / ``open`` launch of the bundle only activates it, so the
everyday browser cannot be opened. The override points the launch at a clone of
the bundle at another path instead.

Invariants under test:
- override set + executable -> that path is launched, native resolver ignored
- override set + not executable / missing / not a path -> FAIL CLOSED (error), never the real bundle
- override unset -> native chromium_executable, byte-for-byte
- the bad-override check happens BEFORE the snapshot (no cookies copied)
- the override changes only what launches the copy, never which source is copied
"""
import stat
from unittest.mock import Mock, patch

import pytest

from browser import launcher
from browser import session_cloud as bs_cloud
from browser import session_real_profile as rp
from hermes_cli import browser_connect as bc


def _make_exec(path):
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _configure(monkeypatch, value):
    monkeypatch.setattr(bs_cloud, "browser_section", lambda: {"use_real_profile": True, "real_profile_binary": value})


class TestRealProfileExecutable:
    def test_override_wins_over_native(self, tmp_path, monkeypatch):
        clone = _make_exec(tmp_path / "Brave Agent")
        _configure(monkeypatch, clone)
        monkeypatch.setattr(bc, "chromium_executable", lambda *a, **k: "/Applications/Real.app/Contents/MacOS/Real")

        assert bc.real_profile_executable("brave") == (clone, None)

    def test_override_expands_user(self, tmp_path, monkeypatch):
        clone = _make_exec(tmp_path / "Brave Agent")
        monkeypatch.setenv("HOME", str(tmp_path))
        _configure(monkeypatch, "~/Brave Agent")

        assert bc.real_profile_executable("brave") == (clone, None)

    def test_missing_override_fails_closed(self, tmp_path, monkeypatch):
        missing = str(tmp_path / "gone")
        _configure(monkeypatch, missing)
        monkeypatch.setattr(bc, "chromium_executable", lambda *a, **k: "/Applications/Real.app/Contents/MacOS/Real")

        path, err = bc.real_profile_executable("brave")
        assert path is None
        assert err and "real_profile_binary" in err and missing in err

    def test_non_executable_override_fails_closed(self, tmp_path, monkeypatch):
        plain = tmp_path / "not-a-binary"
        plain.write_text("", encoding="utf-8")
        plain.chmod(stat.S_IRUSR | stat.S_IWUSR)
        _configure(monkeypatch, str(plain))

        path, err = bc.real_profile_executable("brave")
        assert path is None
        assert err and "real_profile_binary" in err

    def test_relative_override_fails_closed(self, tmp_path, monkeypatch):
        """The gateway and the CLI run from different working directories: a relative path would name
        different files, so it is refused even when it resolves from the current one."""
        _make_exec(tmp_path / "Brave Agent")
        monkeypatch.chdir(tmp_path)
        _configure(monkeypatch, "Brave Agent")
        monkeypatch.setattr(bc, "chromium_executable", lambda *a, **k: "/Applications/Real.app/Contents/MacOS/Real")

        path, err = bc.real_profile_executable("brave")
        assert path is None
        assert err and "real_profile_binary" in err and "absolute" in err

    @pytest.mark.parametrize("value", [123, ["/usr/bin/true"], False])
    def test_an_override_that_is_not_a_path_fails_closed(self, monkeypatch, value):
        _configure(monkeypatch, value)
        monkeypatch.setattr(bc, "chromium_executable", lambda *a, **k: "/Applications/Real.app/Contents/MacOS/Real")

        path, err = bc.real_profile_executable("brave")
        assert path is None
        assert err and "real_profile_binary" in err

    def test_unreadable_settings_are_not_read_as_unset(self, monkeypatch):
        def unreadable():
            raise OSError("cannot read config.yaml")

        monkeypatch.setattr(bs_cloud, "browser_section", unreadable)

        with pytest.raises(bc.RealProfileSettingsUnreadable):
            bc.real_profile_executable("brave")

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_unset_or_blank_keeps_native_resolver(self, monkeypatch, value):
        _configure(monkeypatch, value)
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
        source = tmp_path / "users-browser"
        (source / "Default").mkdir(parents=True)
        monkeypatch.setattr(launcher, "_browsers", {})
        monkeypatch.setattr(launcher, "_procs", {})
        monkeypatch.setattr(rp, "_running", {})
        monkeypatch.setattr(launcher, "_records_dir", lambda _home: records)
        monkeypatch.setattr(launcher, "_start_time", lambda pid: None)
        monkeypatch.setattr("browser.session_cloud.chromium_args", list)
        monkeypatch.setattr(bc, "real_profile_data_dir", lambda *_a, **_k: str(source))
        monkeypatch.setattr(rp, "_chrome_major_version", lambda *_a: None)

    @staticmethod
    def _copy(tmp_path):
        copy_dir = tmp_path / "copy"
        (copy_dir / "Default").mkdir(parents=True)
        (copy_dir / "Default" / "Preferences").write_text("{}", encoding="utf-8")
        (copy_dir / ".hermes-snapshot-complete").write_text("Default", encoding="utf-8")
        return copy_dir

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

        section = {"use_real_profile": True, "real_profile_binary": override}
        with patch.object(bs_cloud, "browser_section", return_value=section), \
             patch("hermes_cli.browser_connect.detect_default_chromium", return_value="brave"), \
             patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
             patch("hermes_cli.browser_connect.snapshot_real_profile", snapshot), \
             patch("hermes_cli.browser_connect.chromium_executable",
                   return_value="/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"), \
             patch.object(launcher, "_spawn", side_effect=fake_spawn), \
             patch.object(bs_cloud, "is_headed_mode", return_value=False):
            return rp.real_profile_cdp()

    def test_launch_uses_override_binary(self, tmp_path):
        copy_dir = self._copy(tmp_path)
        clone = _make_exec(tmp_path / "Brave Agent")
        spawned: list = []
        snapshot = Mock(return_value=(str(copy_dir), None))

        cdp, err = self._resolve(copy_dir, clone, spawned, snapshot)

        assert (cdp, err) == ("ws://127.0.0.1:41000/devtools/browser/x", None)
        assert spawned == [clone], "the clone must be launched, never the real bundle"
        snapshot.assert_called_once_with("brave", choice=("brave", "Default"), dst=str(copy_dir))

    def test_the_version_probe_asks_the_binary_that_is_launched(self, tmp_path, monkeypatch):
        probe = Mock(return_value=None)
        monkeypatch.setattr(rp, "_chrome_major_version", probe)
        copy_dir = self._copy(tmp_path)
        clone = _make_exec(tmp_path / "Brave Agent")

        self._resolve(copy_dir, clone, [], Mock(return_value=(str(copy_dir), None)))

        assert probe.call_args.args[0] == clone

    def test_unset_override_launches_the_detected_binary(self, tmp_path):
        copy_dir = self._copy(tmp_path)
        spawned: list = []

        cdp, err = self._resolve(copy_dir, "", spawned, Mock(return_value=(str(copy_dir), None)))

        assert err is None and cdp
        assert spawned == ["/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"]

    def test_bad_override_fails_closed_before_snapshot(self, tmp_path):
        copy_dir = self._copy(tmp_path)
        snapshot = Mock(return_value=(str(copy_dir), None))
        spawned: list = []

        cdp, err = self._resolve(copy_dir, str(tmp_path / "gone"), spawned, snapshot)

        assert cdp is None
        assert err and "real_profile_binary" in err
        snapshot.assert_not_called()
        assert spawned == []
        assert launcher.get_browser(rp.real_profile_key()) is None
