"""Real-profile local browsing: snapshot the user's default Chromium profile into a Hermes-owned copy and
launch the user's REAL browser binary on it through the launcher.

The real binary (not the packaged Chromium, and never ``--password-store=basic``/``--use-mock-keychain``)
keeps the OS keychain path intact, so macOS cookies decrypt and the copy stays signed in. One shared
browser per profile home serves every session of that profile (concurrent tasks must not launch rival
Chromiums on one copy dir); it is terminated at exit or when THAT profile turns consent off.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from hermes_cli import browser_connect_prep as _prep

logger = logging.getLogger(__name__)

_RP = "browser.use_real_profile is on, but "
# Keep lock contention well inside the agent's 420-second outer tool deadline (an abandoned holder
# may be a daemon worker Python cannot terminate).
_LOCK_TIMEOUT_S = 30.0
# How long the real-profile browser may take to expose its DevTools endpoint.
_LAUNCH_TIMEOUT_S = 30.0
# Ceiling for the ``<binary> --version`` probe behind the headless user agent.
_VERSION_PROBE_TIMEOUT_S = 10.0
# ``<profile>/<this>`` holds Chromium's saved tab/window state, which session restore replays on launch.
_SESSION_RESTORE_DIR = "Sessions"
# OS token of the ordinary-Chrome user agent; any other platform advertises as Linux.
_UA_PLATFORMS = {
    "darwin": "Macintosh; Intel Mac OS X 10_15_7",
    "win32": "Windows NT 10.0; Win64; x64",
}
_UA_PLATFORM_DEFAULT = "X11; Linux x86_64"
# A Windows install keeps its browser files in a directory named after the full version.
_WINDOWS_VERSION_DIR = re.compile(r"\d+\.\d+\.\d+\.\d+")
# One launch lock per profile home (the real-profile browser and its copy dir are per home): a slow or
# abandoned launch in one profile must never make another wait, then fall back to a signed-out browser.
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()
# Extra flags on top of the launcher's base set: no hang monitor / popup blocking / repost prompts on an
# unattended browser driving the user's own sessions.
#
# --disable-features: Chrome >= 158 on macOS encrypts cookies with a different Keychain-derived key ("v11")
# in any user-data-dir other than its own default folder (feature KeychainKeyProviderUserDataDirProtection),
# so it cannot decrypt the snapshot's "v10" cookies and deletes them at startup: every site is signed out.
# Disabling it restores the key the user's own Chrome used. Only the LAST --disable-features switch counts;
# ``build_chromium_argv`` folds every one (base, this, ``browser.chromium_args``) into that last switch.
_REAL_PROFILE_EXTRA_FLAGS = ("--disable-hang-monitor", "--disable-popup-blocking", "--disable-prompt-on-repost",
                             "--disable-features=KeychainKeyProviderUserDataDirProtection")
# Chromium DELETES at startup every cookie it cannot decrypt. A copy whose OS key differs from the source
# profile's (Windows app-bound encryption, a keychain key bound to the default folder, a Linux keyring the
# copy resolves differently) therefore comes up signed out although the snapshot copied every login. Below
# this share of the snapshot's unexpired cookies left in the launched browser, the copy counts as purged.
_MIN_SURVIVING_COOKIE_SHARE = 0.1
_CHROME_EPOCH_OFFSET_S = 11644473600  # Chromium stores cookie times in microseconds since 1601-01-01
_JAR_QUERY_TIMEOUT_S = 10.0
# SQLite VM instructions between two checks of the budget while counting cookies.
_SQLITE_PROGRESS_OPS = 10_000


def real_profile_fallback_note(err: str) -> str:
    """Tool-result note when the real profile can't load and a fresh browser serves instead: the browser keeps
    working (a consented user is never left with no browser), and the model is told it is signed out."""
    return (f"{err} Using a fresh browser without the user's logins for this session instead; "
            "tell the user if the task needs their accounts.")


def _unsupported_reason(browser) -> Optional[str]:
    """Why the default browser's profile can't be used, else None. A pre-release channel lives in a profile
    dir we don't resolve; normalizing it to the stable family would drive a DIFFERENT account."""
    from hermes_cli.browser_connect import UNSUPPORTED_CHANNEL
    if browser is None:
        return (_RP + "your default browser is not a supported Chromium browser (Chrome, Edge, Brave, "
                "Brave Origin, Chromium). Real-profile browsing requires a Chromium default; set one or turn the toggle off.")
    if browser == UNSUPPORTED_CHANNEL:
        return (_RP + "your default browser is a pre-release Chromium channel (Beta / Dev / Canary), which "
                "real-profile browsing does not support. Set your default to a "
                "stable Chrome / Edge / Brave / Brave Origin / Chromium, or turn the toggle off.")
    return None


def _snapshot_error(err: str) -> str:
    """A locked profile adds the approved-close command, which the agent must ASK the user about first."""
    from hermes_cli.browser_connect import _PROFILE_LOCKED_PREFIX
    if err and err.startswith(_PROFILE_LOCKED_PREFIX):
        return (err[len(_PROFILE_LOCKED_PREFIX):] + " To close it (only after the user approves — it "
                "quits their browser and loses unsaved tabs), run: `hermes browser close-profile`; the next "
                "browser session then uses the profile.")
    return f"{_RP}{err}"


def _home_lock() -> threading.Lock:
    from hermes_constants import hermes_home_key
    with _locks_guard:
        return _locks.setdefault(hermes_home_key(), threading.Lock())


def real_profile_key() -> str:
    """Launcher key of the CURRENT profile's real-profile browser. Per home: one process serves many profiles,
    so a consent-off profile must never stop another's browser, nor a consenting one reuse its cookie jar."""
    from hermes_constants import hermes_home_key
    return f"hermes-real-profile@{hermes_home_key()}"


def terminate_real_profile_browser() -> None:
    """Stop this profile's real-profile browser if this process launched it (idempotent)."""
    from browser.launcher import stop_browser
    stop_browser(real_profile_key())


def _consent_revoked() -> tuple[None, None]:
    """Consent off: stop the copy-browser and delete the snapshot store (copies of cookies/logins), so
    revoking consent actually removes the credential copies."""
    terminate_real_profile_browser()
    try:
        from hermes_cli.browser_connect import cleanup_real_profile_snapshots
        cleanup_real_profile_snapshots()
    except OSError as exc:
        logger.debug("real-profile cleanup-on-consent-off failed: %s", exc)
    return None, None


def _snapshot_cookie_rows(copy_dir: str) -> int:
    """Unexpired persistent cookies in the snapshot the copy-browser will open (0 when none/unreadable).
    Session cookies (expiry 0) are left out: a fresh start does not load them, whatever the key. Read
    from the copy AFTER the snapshot, so a merged cookie store is counted as merged. The query spends
    from the preparation budget: running out raises ``PreparationTimeout``, never counts as 0."""
    default = Path(copy_dir) / "Default"
    db = next((p for p in (default / "Network" / "Cookies", default / "Cookies") if p.is_file()), None)
    if db is None:
        return 0
    now = int((time.time() + _CHROME_EPOCH_OFFSET_S) * 1_000_000)
    query_budget = _prep.remaining(_JAR_QUERY_TIMEOUT_S)
    deadline = time.monotonic() + query_budget
    try:
        with contextlib.closing(sqlite3.connect(f"{db.absolute().as_uri()}?mode=ro", uri=True,
                                                timeout=query_budget)) as con:
            con.set_progress_handler(lambda: int(time.monotonic() >= deadline), _SQLITE_PROGRESS_OPS)
            return int(con.execute("SELECT count(*) FROM cookies WHERE expires_utc > ?", (now,)).fetchone()[0])
    except sqlite3.Error as exc:
        logger.debug("real-profile: could not count the snapshot's cookies in %s: %s", db, exc)
        _prep.remaining()  # the budget, not the database, may have interrupted the query
        return 0


def _live_cookie_count(cdp_url: str) -> Optional[int]:
    """Cookies the launched browser actually holds (``Storage.getCookies`` waits for the cookie store's load,
    so undecryptable rows are already gone); None when the browser can't be asked. Every wait spends from
    the preparation budget: running out raises ``PreparationTimeout`` (the launcher then discards the
    unverified browser), it never reads as "could not ask"."""
    from websockets.exceptions import WebSocketException
    from websockets.sync.client import connect
    from agent.proxy_bypass import loopback_connect_kwargs
    try:
        with connect(cdp_url, open_timeout=_prep.remaining(_JAR_QUERY_TIMEOUT_S), close_timeout=2, max_size=None,
                     **loopback_connect_kwargs(cdp_url)) as ws:
            ws.send(json.dumps({"id": 1, "method": "Storage.getCookies"}))
            deadline = time.monotonic() + _JAR_QUERY_TIMEOUT_S
            while time.monotonic() < deadline:
                msg = json.loads(ws.recv(timeout=_prep.remaining(_JAR_QUERY_TIMEOUT_S)))
                if msg.get("id") == 1:
                    return len((msg.get("result") or {}).get("cookies") or []) if "error" not in msg else None
    except _prep.PreparationTimeout:
        raise  # a TimeoutError, but not an unanswered browser: the whole preparation is out of time
    except (OSError, TimeoutError, ValueError, WebSocketException) as exc:
        logger.debug("real-profile: could not read the copy-browser's cookies: %s", exc)
        _prep.remaining()  # the budget, not the browser, may have ended the wait
    return None


def _purged_copy_error(browser_name: str, copy_dir: str, copied: int, live: int) -> str:
    """Drop the snapshot's done marker of a copy whose cookies Chromium deleted, so a later locked-profile
    launch can't reuse that signed-out copy as if it held the user's logins; the launcher stops the browser."""
    from hermes_cli.browser_connect import _SNAPSHOT_DONE_MARKER
    with contextlib.suppress(OSError):
        os.unlink(os.path.join(copy_dir, _SNAPSHOT_DONE_MARKER))
    return (f"{_RP}{browser_name} deleted the copied cookies when it started on the copy ({live} of {copied} "
            "left): it could not decrypt them, because the copy's encryption key differs from your own "
            "profile's (Chrome's app-bound cookie encryption on Windows does this). The copy would be signed "
            "out of every site. To browse signed in, start your browser with a debugging port and attach it "
            "with /browser connect, or turn the toggle off.")


def _windows_install_major_version(real_binary: str) -> Optional[str]:
    """Major version of a Windows Chromium install, read from the version-named directory beside the
    executable (``...\\Application\\152.1.94.121\\``), else None; the browser itself is never run."""
    try:
        versions = [tuple(int(part) for part in name.split("."))
                    for name in os.listdir(os.path.dirname(real_binary)) if _WINDOWS_VERSION_DIR.fullmatch(name)]
    except OSError:
        return None
    return str(max(versions)[0]) if versions else None


def _chrome_major_version(real_binary: str) -> Optional[str]:
    """Major version the binary reports (``Brave Browser 152.1.94.121`` -> ``152``), else None.
    The probe spends from the preparation budget like the rest of the launch.

    Never run on Windows: a Chromium binary there does not handle ``--version`` and, started without a
    ``--user-data-dir``, can open the user's REAL profile; the install directory names the version instead."""
    if sys.platform == "win32":
        return _windows_install_major_version(real_binary)
    try:
        proc = subprocess.run([real_binary, "--version"], capture_output=True, check=False,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=_prep.remaining(_VERSION_PROBE_TIMEOUT_S), stdin=subprocess.DEVNULL)
    except (subprocess.SubprocessError, OSError):
        _prep.remaining()  # the budget, not the binary, may have cut the probe short
        return None
    m = re.search(r"(\d+)\.\d+\.\d+", f"{proc.stdout or ''} {proc.stderr or ''}")
    return m.group(1) if m else None


def _headless_user_agent(real_binary: str) -> Optional[str]:
    """Ordinary-Chrome UA for the headless launch; None when the version cannot be resolved.

    New headless advertises ``HeadlessChrome/<v>``, and sites that gate on the UA STRING refuse it
    even though the engine is perfectly current: WhatsApp Web answers a fully up-to-date headless
    Chromium 152 with its "WhatsApp works with Google Chrome 100+ / update Chrome" page, which no
    relaunch can clear. Advertise the same version under the ordinary ``Chrome/`` token instead.
    The version is read from the binary itself, so a browser update never leaves a stale UA behind;
    an unreadable version returns None and the launch keeps the native UA rather than lying about
    which engine is running. Headless only — a headed window already sends the ordinary UA.
    """
    major = _chrome_major_version(real_binary)
    if not major:
        return None
    platform = _UA_PLATFORMS.get(sys.platform, _UA_PLATFORM_DEFAULT)
    return (f"Mozilla/5.0 ({platform}) AppleWebKit/537.36 (KHTML, like Gecko) "
            f"Chrome/{major}.0.0.0 Safari/537.36")


def _purge_session_restore_state(copy_dir: str) -> None:
    """Drop Chromium's saved tab/window state so a launch starts with no restored tabs.

    The copy is a LONG-LIVED directory reused by every launch, so Chromium's ordinary session
    restore replays the previous run's tabs into the new one. Measured on Brave 152 headless:
    the tabs come back after a graceful SIGTERM (``exit_type`` = ``Normal``) just as they do
    after a SIGKILL, so this state — not the exit kind — is the only lever. Across relaunches
    it compounds: an assistant profile reached 128 pages / 79 workers / 7.5 GB RSS, which
    wedges ``Runtime.evaluate`` behind the renderer load and leaves the browser too busy to
    answer SIGTERM. Restoring tabs has no value here anyway — every ``browser_exec`` call
    drives the tab it opens or is attached to.

    Only ``<profile>/Sessions`` is removed. Logins are unaffected: cookies live in ``Cookies``,
    passwords in ``Login Data``, and site-side sessions (WhatsApp Web's linked device) in
    ``IndexedDB``. Best-effort — a failure here must never block a launch.
    """
    try:
        entries = os.listdir(copy_dir)
    except OSError:
        return
    for name in entries:
        sessions = os.path.join(copy_dir, name, _SESSION_RESTORE_DIR)
        if os.path.isdir(sessions):
            shutil.rmtree(sessions, ignore_errors=True)


def _launch(browser_name: str) -> tuple[Optional[str], Optional[str]]:
    from hermes_cli.browser_connect import real_profile_copy_dir, real_profile_executable, snapshot_real_profile
    from browser.launcher import _resolve_headed, launch_chromium
    from browser.session import build_browser_env, ensure_screen_for_headed_chromium
    # Resolved BEFORE the snapshot (which runs inside launch_chromium's prepare step): a bad
    # browser.real_profile_binary fails closed without copying a single cookie.
    real_binary, binary_err = real_profile_executable(browser_name)
    if binary_err:
        return None, f"{_RP}{binary_err}"
    if real_binary is None:
        return None, f"{_RP}the real browser binary for '{browser_name}' could not be found. Reinstall it or turn the toggle off."
    snapshot_failure: list[str] = []
    copied_cookies: list[int] = []
    copy_dir = real_profile_copy_dir(browser_name)

    def overlay() -> Optional[str]:
        # The snapshot overlay rewrites Cookies / Login Data, so it runs inside the launcher's cross-process
        # step on the copy dir: never beside another process's copy, never under a live copy-browser (maybe
        # from an earlier Hermes process; the launcher ATTACHES to that one instead).
        copied, err = snapshot_real_profile(browser_name)
        if err or not copied:
            snapshot_failure.append(_snapshot_error(err))
            return snapshot_failure[0]
        _purge_session_restore_state(copied)
        copied_cookies.append(_snapshot_cookie_rows(copied))
        _prep.remaining()  # a snapshot that spent the whole budget must not start a browser nobody waits for
        return None

    def jar_survived(launched) -> Optional[str]:
        # Inside the launcher's step too: another process must not attach to a copy that lost its cookies.
        if not copied_cookies or not copied_cookies[0]:
            return None
        live = _live_cookie_count(launched.cdp_url)
        if live is None or live >= copied_cookies[0] * _MIN_SURVIVING_COOKIE_SHARE:
            return None
        logger.warning("real-profile: %s deleted the snapshot's cookies at startup (%d of %d left)",
                       browser_name, live, copied_cookies[0])
        snapshot_failure.append(_purged_copy_error(browser_name, copy_dir, copied_cookies[0], live))
        return snapshot_failure[0]

    ensure_screen_for_headed_chromium()
    # The env and the headed decision are resolved here and handed to the launcher, so the user-agent
    # override below applies to exactly the launches that run headless.
    env = build_browser_env()
    extra_args = _REAL_PROFILE_EXTRA_FLAGS
    if not _resolve_headed(None, env):
        user_agent = _headless_user_agent(real_binary)
        if user_agent:
            extra_args += (f"--user-agent={user_agent}",)
    launched, err = launch_chromium(real_profile_key(), executable=real_binary,
                                    user_data_dir=copy_dir, ephemeral=False,
                                    extra_args=extra_args, env=env, sandbox_bypass=False, prepare=overlay,
                                    verify=jar_survived,
                                    # a callable: read where the start wait begins, i.e. AFTER the copy above spent its share
                                    timeout=lambda: _prep.remaining(_LAUNCH_TIMEOUT_S))
    if launched is None:
        if snapshot_failure:
            return None, snapshot_failure[0]
        _prep.remaining()  # a wait the call's budget cut short is a timeout, not a failed browser to fall back on
        return None, f"{_RP}the real-profile browser failed to start: {err}"
    logger.info("real-profile browser ready for %s at %s (%s)", browser_name, launched.http_url, launched.user_data_dir)
    return launched.cdp_url, None


def real_profile_cdp() -> tuple[Optional[str], Optional[str]]:
    """``(cdp_url, error)`` for consented real-profile browsing.

    Snapshot → launch the real binary on the copy (or attach to the one already running) → its CDP URL.
    ``(None, message)`` when it can't (callers fall back to a fresh browser and report the message);
    ``(None, None)`` when consent is off. The lock wait, snapshot and launch spend from the caller's
    preparation budget (``hermes_cli.browser_connect_prep``; ``browser_exec`` opens one per call), so a
    stalled preparation can neither outlive the tool call nor queue every later call behind its lock.
    A spent budget is NOT a failure to fall back on: its message is a ``prep.TimedOutReason``, which the
    budget-aware callers (exec routing, the session layer) turn into a retryable refusal."""
    from browser.session_cloud import use_real_profile
    if not use_real_profile():
        return _consent_revoked()
    # Lightpanda cannot load a Chromium profile; checked before default-browser detection so a host with no
    # Chromium default still reports the actionable engine conflict.
    from browser.lightpanda import using_lightpanda_engine
    if using_lightpanda_engine():
        return None, (_RP + "browser.engine is set to 'lightpanda', which cannot load a real Chromium profile. "
                      "Set browser.engine to 'auto' to use real-profile browsing, or turn the toggle off.")
    lock = _home_lock()
    try:
        acquired = lock.acquire(timeout=_prep.remaining(_LOCK_TIMEOUT_S))
        if not acquired:
            _prep.remaining()  # the call's budget, not the lock cap, ended the wait: a timeout, not contention
    except _prep.PreparationTimeout as exc:
        return None, _prep.TimedOutReason(f"{_RP}{exc}")
    if not acquired:
        return None, (_RP + "the real-profile browser is already being prepared by another call that has not "
                      "finished. Retry after that call completes, or restart Hermes if it was abandoned.")
    try:
        from browser.launcher import get_browser
        running = get_browser(real_profile_key())
        if running is not None:
            return running.cdp_url, None
        from hermes_cli.browser_connect import detect_default_chromium
        browser_name = detect_default_chromium()
        unsupported = _unsupported_reason(browser_name)
        if unsupported:
            return None, unsupported
        return _launch(browser_name)
    except _prep.PreparationTimeout as exc:
        return None, _prep.TimedOutReason(f"{_RP}{exc}")
    finally:
        lock.release()
