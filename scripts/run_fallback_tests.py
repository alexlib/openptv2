"""Run the pure-Python fallback tests (tests/unit/test_*_coverage.py).

Moves the compiled algorithms/ extensions aside so the interpreted .py sources
load, runs the tests, then restores the extensions (even on failure).
Works on any platform: handles both .so and .pyd.

    uv run python scripts/run_fallback_tests.py [extra pytest args]
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALGO = ROOT / "src" / "openptv2" / "algorithms"


def main() -> int:
    exts = [*ALGO.glob("*.so"), *ALGO.glob("*.pyd")]
    if not exts:
        print("No compiled extensions found in algorithms/; build them first "
              "(uv run python setup.py build_ext --inplace).", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        stash = Path(tmp)
        moved = []
        try:
            for ext in exts:
                shutil.move(ext, stash / ext.name)
                moved.append(ext)
            probe = subprocess.call(
                [sys.executable, "-c",
                 "import sys, openptv2; sys.exit(1 if openptv2.is_compiled() else 0)"],
                cwd=ROOT,
            )
            if probe != 0:
                print("openptv2 still imports compiled code; fallback run would "
                      "not test the interpreted path.", file=sys.stderr)
                return 2
            unit = ROOT / "tests" / "unit"
            files = [
                *unit.glob("test_*_coverage.py"),
                unit / "test_epi_dataclasses.py",
                unit / "test_assess_sentinel.py",
                unit / "test_ray_tracing_robustness.py",
            ]
            cmd = [
                sys.executable, "-m", "pytest",
                *sorted(str(p) for p in files),
                "-m", "", "-q", *sys.argv[1:],
            ]
            return subprocess.call(cmd, cwd=ROOT)
        finally:
            for ext in moved:
                shutil.move(stash / ext.name, ext)


if __name__ == "__main__":
    sys.exit(main())
