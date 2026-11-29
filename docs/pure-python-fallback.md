# Pure-Python fallback tests

`tests/unit/test_*_coverage.py` (about 25 files) run the `algorithms/*.py` sources
**interpreted**, not compiled — each guards itself with `if is_compiled():
pytest.skip(...)`, so under the normal compiled build (the default `uv run
pytest`) they always skip. They exist for two reasons:

1. **Line coverage.** `coverage.py` can't see into a compiled `.pyd`/`.so`
   (see `docs/coverage-to-100-plan.md`), so these are the only tests that ever
   report real line coverage for `algorithms/`.
2. **The pure-Python backup path.** If the Cython build fails on a user's
   machine (missing compiler, ABI mismatch, etc.), `openptv2` still imports
   and runs on the interpreted `.py` sources — `cython.compiled` is just
   `False` and every module falls back automatically. These tests (about 1250
   with `test_epi_dataclasses.py` and `test_assess_sentinel.py`) are the
   only thing that actually exercises that fallback; without them a break in
   it would go unnoticed until a user hit it. CI runs them (the
   `fallback` job) because the fallback was broken from
   2026-08-22 (`Coord2d`/`Candidate` lost their dataclass fields) until
   2026-10-02 without anyone noticing.

Run them with the portable script (moves the compiled extensions aside, restores
them afterwards, works for `.so` and `.pyd`):

```bash
uv run python scripts/run_fallback_tests.py
```

CI runs this as the `fallback` job in `.github/workflows/ci.yml`.

Do **not** run the full suite this way — hot-path tests (`test_track.py`,
`test_track3d.py`, `test_correspondences.py`, the batch/tracking-quality
tests) run real per-particle loops over real datasets and are 50-100x slower
uncompiled; they can run for tens of minutes without failing. The
`*_coverage.py` files use tiny synthetic fixtures specifically so this check
stays fast (<15s) — that's the intended scope for this mode, not a general
"run everything without Cython" substitute.

Last verified 2026-10-02: passes clean (1256/1256, Python 3.13, Cython 3.3.0)
after fixing `Coord2d`/`Candidate` (annotation-only dataclass fields), the
unbound `grid_head_2` locals in `trackcorr_loop_fast`, and two stale kernel
tests. Earlier (2026-08-21) the same mode caught three real bugs the compiled
build's `@cython.boundscheck(False)` hides — see `git log --oneline --
src/openptv2/algorithms/track.py src/openptv2/algorithms/track_kernels_search.py`.
Re-run this before relying on the fallback after any change to `algorithms/`.
