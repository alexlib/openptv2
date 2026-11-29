"""Run the pure-Python fallback tests (tests/unit/test_*_coverage.py).

Moves the compiled algorithms/ extensions aside so the interpreted .py sources
load, runs the tests, then restores the extensions (even on failure).
Works on any platform: handles both .so and .pyd.

    uv run python scripts/run_fallback_tests.py [extra pytest args]
"""

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALGO = ROOT / "src" / "openptv2" / "algorithms"


def main() -> int:
    exts = [*ALGO.glob("*.so"), *ALGO.glob("*.pyd")]
    with tempfile.TemporaryDirectory() as tmp:
        stash = Path(tmp)
        moved = []
        try:
            for ext in exts:
                ext.rename(stash / ext.name)
                moved.append(ext)
            unit = ROOT / "tests" / "unit"
            files = [
                *unit.glob("test_*_coverage.py"),
                unit / "test_epi_dataclasses.py",
                unit / "test_assess_sentinel.py",
            ]
            cmd = [
                sys.executable, "-m", "pytest",
                *sorted(str(p) for p in files),
                "-m", "", "-q", *sys.argv[1:],
            ]
            return subprocess.call(cmd, cwd=ROOT)
        finally:
            for ext in moved:
                (stash / ext.name).rename(ext)


if __name__ == "__main__":
    sys.exit(main())
