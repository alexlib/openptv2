"""The headless core and the plugins load no GUI toolkit.

Switching to another GUI system must stay easy, and batch runs must not need
one: importing the core, any built-in plugin or the batch command, and a real
batch run, load no toolkit module (not even the ``traits`` core) and no
``openptv2.gui`` module. Only ``openptv2.gui`` may.
docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decision 17.

Each check runs in a fresh interpreter: modules imported by other tests in this
process would hide what the import itself loads.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.ci

TOOLKITS = ("traits", "traitsui", "pyface", "chaco", "enable", "kiva", "PySide6", "PyQt5", "PyQt6", "marimo")
ROOT = Path(__file__).resolve().parents[2]

REPORT = f"""
import json, sys
tk = sorted({{m.split(".")[0] for m in sys.modules}} & set({TOOLKITS!r}))
gui = sorted(m for m in sys.modules if m == "openptv2.gui" or m.startswith("openptv2.gui."))
print("REPORT" + json.dumps({{"toolkits": tk, "gui": gui}}))
"""


def _loaded(code: str, cwd: Path = ROOT) -> dict:
    out = subprocess.run(
        [sys.executable, "-c", code + REPORT], capture_output=True, text=True, cwd=cwd, timeout=600
    )
    assert out.returncode == 0, out.stderr[-2000:]
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("REPORT")][-1]
    return json.loads(line[len("REPORT"):])


@pytest.mark.parametrize(
    "module",
    [
        "openptv2",
        "openptv2.pipeline",
        "openptv2.config",
        "openptv2.storage",
        "openptv2.plugins",
        "openptv2.plugins.loader",
        "openptv2.batch.pyptv_batch",
        "openptv2.batch.pyptv_batch_parallel",
        "openptv2.tracker",
        "openptv2.cli",
    ],
)
def test_importing_the_core_loads_no_toolkit(module):
    assert _loaded(f"import {module}") == {"toolkits": [], "gui": []}


def test_importing_every_built_in_plugin_loads_no_toolkit():
    code = (
        "import importlib\n"
        "from openptv2.plugins import loader\n"
        "mods = set(loader.BUILTIN_DETECTION_PLUGINS.values()) | set(loader.BUILTIN_CORRESPONDENCE_PLUGINS.values()) | set(loader.BUILTIN_TRACKING_PLUGINS.values())"
        " | set(loader.TRACKER_MODULES.values())\n"
        "for m in sorted(mods):\n"
        "    importlib.import_module(m)\n"
    )
    assert _loaded(code) == {"toolkits": [], "gui": []}


def test_a_batch_run_loads_no_toolkit(tmp_path):
    """Imports inside functions count too: a real sequence and tracking run."""
    src = ROOT / "test_data" / "test_cavity_small"
    if not src.exists():
        pytest.skip("test_cavity_small not found")
    work = tmp_path / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(src / part, work / part)
    shutil.copy(src / "parameters_Run1.yaml", work / "parameters_Run1.yaml")
    code = (
        "import contextlib, io, warnings\n"
        "warnings.simplefilter('ignore')\n"
        "from openptv2.batch.pyptv_batch import run_batch\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        f"    run_batch({str(work / 'parameters_Run1.yaml')!r}, 10000, 10002, mode='both')\n"
    )
    assert _loaded(code, cwd=work) == {"toolkits": [], "gui": []}
