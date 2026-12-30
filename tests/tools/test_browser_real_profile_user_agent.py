"""Tests for the real-profile headless user-agent override.

Chrome's new headless advertises ``HeadlessChrome/<version>``. Sites that gate on the UA
string then refuse a browser that is perfectly current: WhatsApp Web answers a headless
Chromium 152 with "WhatsApp works with Google Chrome 100+ / update Chrome" (reproduced
2026-09-10 on the Brave clone; the same launch with an ordinary ``Chrome/`` UA reaches the
QR login page). Relaunching cannot clear it, so the launch advertises the SAME version
under the ordinary token.

Invariants under test:
- headless launch -> ``--user-agent`` present, carrying the binary's own major version and
  no "Headless" anywhere
- headed launch -> no ``--user-agent`` (a window already sends the ordinary UA)
- version unreadable (probe fails / unparsable) -> NO flag, native UA kept; never a guessed
  version, and the launch still proceeds
"""
import subprocess
from unittest.mock import Mock, patch

import pytest

from browser import launcher
from browser import session as bs
from browser import session_cloud as bs_cloud
from browser import session_real_profile as rp

_HEADED_ENV = {"DISPLAY": ":0"}  # a headed launch only holds where there is a display (a Linux host without one stays headless)


@pytest.fixture(autouse=True)
def _isolated_launcher(tmp_path, monkeypatch):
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
    monkeypatch.setattr("hermes_cli.browser_connect.real_profile_data_dir", lambda *_a, **_k: str(source))
    monkeypatch.setattr(bs, "ensure_screen_for_headed_chromium", lambda: None)


def _argv_of(monkeypatch, tmp_path, *, headed=False, version_output="Brave Browser 152.1.94.121"):
    """Resolve the real-profile browser with everything stubbed; return the argv the launcher spawned."""
    copy_dir = tmp_path / "copy"
    (copy_dir / "Default").mkdir(parents=True)
    (copy_dir / "Default" / "Preferences").write_text("{}", encoding="utf-8")
    (copy_dir / ".hermes-snapshot-complete").write_text("Default", encoding="utf-8")
    recorded = {}

    class FakeChrome:
        pid = 2147483000

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    def fake_run(argv, **kwargs):
        assert argv[1] == "--version"
        if version_output is None:
            raise OSError("cannot execute")
        return subprocess.CompletedProcess(argv, 0, stdout=version_output, stderr="")

    def fake_spawn(argv, env, user_data_dir):
        recorded["argv"] = argv
        (copy_dir / "DevToolsActivePort").write_text("51234\n/devtools/browser/x\n", encoding="utf-8")
        return FakeChrome()

    monkeypatch.setattr(rp.subprocess, "run", fake_run)
    if headed:
        monkeypatch.setattr(bs, "build_browser_env", lambda: dict(_HEADED_ENV))
    with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
         patch("hermes_cli.browser_connect.detect_default_chromium", return_value="brave"), \
         patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
         patch("hermes_cli.browser_connect.snapshot_real_profile", return_value=(str(copy_dir), None)), \
         patch("hermes_cli.browser_connect.chromium_executable", return_value="/clone/Brave Agent"), \
         patch.object(launcher, "_spawn", side_effect=fake_spawn), \
         patch.object(bs_cloud, "is_headed_mode", return_value=headed):
        cdp, err = rp.real_profile_cdp()
    assert (cdp, err) == ("ws://127.0.0.1:51234/devtools/browser/x", None)
    return recorded["argv"]


def _user_agent_flags(argv):
    return [a for a in argv if a.startswith("--user-agent=")]


class TestHeadlessUserAgent:
    def test_headless_launch_advertises_ordinary_chrome(self, tmp_path, monkeypatch):
        argv = _argv_of(monkeypatch, tmp_path)

        assert "--headless=new" in argv
        flags = _user_agent_flags(argv)
        assert len(flags) == 1
        ua = flags[0].split("=", 1)[1]
        assert "Headless" not in ua
        assert "Chrome/152.0.0.0" in ua  # the binary's OWN major version, not a pinned one
        # The unattended-browser flags are kept; the launcher folds the Keychain feature into its one
        # --disable-features switch (Chromium honours only the last), so that flag is not in argv verbatim.
        verbatim = {f for f in rp._REAL_PROFILE_EXTRA_FLAGS if not f.startswith("--disable-features=")}
        assert verbatim <= set(argv)
        features = [a for a in argv if a.startswith("--disable-features=")]
        assert len(features) == 1
        assert "KeychainKeyProviderUserDataDirProtection" in features[0].split("=", 1)[1].split(",")

    def test_headed_launch_keeps_the_native_user_agent(self, tmp_path, monkeypatch):
        argv = _argv_of(monkeypatch, tmp_path, headed=True)

        assert "--headless=new" not in argv
        assert _user_agent_flags(argv) == []

    @pytest.mark.parametrize("version_output", [None, "", "Brave Browser (unknown)"])
    def test_unreadable_version_keeps_the_native_user_agent(
        self, tmp_path, monkeypatch, version_output
    ):
        """Fail OPEN: no flag rather than a guessed version, and the launch still happens."""
        argv = _argv_of(monkeypatch, tmp_path, version_output=version_output)

        assert "--headless=new" in argv
        assert _user_agent_flags(argv) == []

    def test_shared_extra_flags_are_not_mutated(self, tmp_path, monkeypatch):
        """The override is per launch: the module's flag tuple never accumulates a user agent."""
        _argv_of(monkeypatch, tmp_path)

        assert not [f for f in rp._REAL_PROFILE_EXTRA_FLAGS if f.startswith("--user-agent=")]


class TestChromeMajorVersion:
    @pytest.mark.parametrize(
        "output, expected",
        [
            ("Brave Browser 152.1.94.121", "152"),
            ("Google Chrome 152.0.7977.83", "152"),
            ("Chromium 141.0.7390.54 snap", "141"),
            ("Microsoft Edge 152.0.3485.66", "152"),
            ("", None),
            ("Brave Browser", None),
        ],
    )
    def test_parses_the_major_version(self, monkeypatch, output, expected):
        monkeypatch.setattr(
            rp.subprocess, "run",
            lambda argv, **kw: subprocess.CompletedProcess(argv, 0, stdout=output, stderr=""))

        assert rp._chrome_major_version("/clone/browser", {}, "linux") == expected

    def test_probe_failure_is_not_fatal(self, monkeypatch):
        def boom(argv, **kwargs):
            raise subprocess.TimeoutExpired(argv, 10)

        monkeypatch.setattr(rp.subprocess, "run", boom)

        assert rp._chrome_major_version("/clone/browser", {}, "linux") is None
        assert rp._headless_user_agent("/clone/browser", {}, "linux") is None

    def test_probe_runs_in_the_environment_it_is_handed(self, monkeypatch):
        seen = {}

        def fake_run(argv, **kwargs):
            seen["env"] = kwargs["env"]
            return subprocess.CompletedProcess(argv, 0, stdout="Chromium 141.0.7390.54", stderr="")

        monkeypatch.setattr(rp.subprocess, "run", fake_run)

        rp._chrome_major_version("/clone/browser", {"PATH": "/usr/bin"}, "linux")

        assert seen["env"] == {"PATH": "/usr/bin"}

    def test_windows_never_runs_the_browser_and_reads_the_install_directory(self, tmp_path, monkeypatch):
        """A Windows Chromium does not handle ``--version`` and, without a ``--user-data-dir``, can open the
        user's real profile: the version comes from the version-named directory beside the executable."""
        app = tmp_path / "Application"
        for name in ("151.0.7000.1", "152.1.94.121", "SetupMetrics", "notes"):
            (app / name).mkdir(parents=True)
        (app / "brave.exe").write_text("", encoding="utf-8")
        monkeypatch.setattr(rp.subprocess, "run", Mock(side_effect=AssertionError("must not run the browser")))

        assert rp._chrome_major_version(str(app / "brave.exe"), {}, "win32") == "152"
        assert "Chrome/152.0.0.0" in rp._headless_user_agent(str(app / "brave.exe"), {}, "win32")

    def test_windows_without_a_version_directory_keeps_the_native_user_agent(self, tmp_path, monkeypatch):
        monkeypatch.setattr(rp.subprocess, "run", Mock(side_effect=AssertionError("must not run the browser")))

        assert rp._chrome_major_version(str(tmp_path / "brave.exe"), {}, "win32") is None
        assert rp._chrome_major_version(str(tmp_path / "missing" / "brave.exe"), {}, "win32") is None

    def test_probe_spends_from_the_preparation_budget(self, monkeypatch):
        """The ``--version`` probe never outlives what the call has left."""
        from hermes_cli import browser_connect_prep as prep

        seen = {}

        def fake_run(argv, **kwargs):
            seen["timeout"] = kwargs["timeout"]
            return subprocess.CompletedProcess(argv, 0, stdout="Brave Browser 152.1.94.121", stderr="")

        monkeypatch.setattr(rp.subprocess, "run", fake_run)
        with prep.budget(3):
            assert rp._chrome_major_version("/clone/browser", {}, "linux") == "152"
        assert 0 < seen["timeout"] <= 3

    @pytest.mark.platforms("macos")
    def test_platform_token_on_macos(self, monkeypatch):
        monkeypatch.setattr(rp, "_chrome_major_version", lambda *_a: "152")

        assert "Macintosh; Intel Mac OS X 10_15_7" in rp._headless_user_agent("/b", {})

    def test_platform_token_follows_the_host(self, monkeypatch):
        monkeypatch.setattr(rp, "_chrome_major_version", lambda *_a: "152")

        assert "Windows NT 10.0; Win64; x64" in rp._headless_user_agent("/b", {}, "win32")
        assert "X11; Linux x86_64" in rp._headless_user_agent("/b", {}, "linux")
