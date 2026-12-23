"""The plugin host child starts on an interpreter that has the checkout and no dependency."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from hermes_cli._startup_fast import project_root_str


@pytest.mark.parametrize("argv", [["-m", "hermes_cli.plugin_host_child"],
                                  ["-m", "hermes_cli.plugin_host_child", "--extract-profiles", "missing", "missing"]],
                         ids=["host", "extract-profiles"])
def test_the_child_reaches_its_bootstrap_without_the_dependencies(argv, tmp_path):
    """PM strips the dependency path from a profile child's env, and only the child's own bootstrap restores it.
    ``-S`` leaves out this interpreter's site-packages; a stand-in bootstrap ends the run where the real one starts."""
    stand_in = tmp_path / "first"
    stand_in.mkdir()
    (stand_in / "hermes_bootstrap.py").write_text("import os\nos._exit(42)\n", encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    env["PYTHONPATH"] = os.pathsep.join([str(stand_in), project_root_str()])
    done = subprocess.run([sys.executable, "-P", "-S", "-B", *argv], env=env, cwd=tmp_path, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, check=False)
    assert done.returncode == 42, done.stderr
