# OpenPTV2 Status & Roadmap

**Current release:** `v0.6.1` (2026-11-29)  
**Active branch:** `feat/pipeline-extract`  
**Last updated:** 2026-12-04  
**Architecture reference:** [`docs/decisions/ADR-002-pipeline-and-context.md`](docs/decisions/ADR-002-pipeline-and-context.md), [`docs/developer_guide/pipeline-migration.md`](docs/developer_guide/pipeline-migration.md)

---

## 1. What Is Done

### Baseline (`main` / `v0.6.1` + branch base commits)
- **Single-engine Cython 3 / Pure Python runtime:** `src/openptv2/algorithms/` is the sole algorithm implementation path, with pure-Python fallback tested in CI (`scripts/run_fallback_tests.py`).
- **Python 3.14 & free-threaded (`cp314t`) wheels:** Built alongside `cp311`–`cp313` (see [`docs/developer_guide/free_threading.md`](docs/developer_guide/free_threading.md)).
- **Mypy enforcement in CI:** `uv run mypy src/openptv2/` is clean and enforced in CI (with `algorithms/` and `gui/` excluded).
- **Agent & contributor setup:** `CLAUDE.md`, `AGENTS.md`, `GLOSSARY.md`, and `docs/agents/` (GitHub Issues, triage labels, single-context domain docs) are configured.

### On `main` since `v0.6.1`, not yet in this branch (PRs #69, #70, merged 2026-12-04)
Ported from liboptv's `feature/dynamic-max-targets` branch (0.4.0rc2), plus the limits that stopped dense runs. Plan and measurements: [`docs/plans/2026-12-04-beyond-20k-targets.md`](docs/plans/2026-12-04-beyond-20k-targets.md).
- **#69, two tracking fixes:**
  - The candidate search in tracking skipped the first 1–6 targets of a window from 8,190 targets per camera on. Fixed in all 7 copies.
  - A frame missing from the store took the particles and targets of the frame read before into its buffer slot, and they were written back as its own. A frame now starts empty.
- **#70, past 20,000 targets per camera:**
  - Detection no longer stops at 10,000 targets per image (it kept the top of the image, silently).
  - Tracker frame buffers are sized from target counts too, not only particle counts.
  - The best 80 link candidates per particle are kept, and the best 200 epipolar candidates per target by `corr/dist`, not the first ones found. `set_candidate_limit(n)` in `openptv2.algorithms.correspondences` changes the 200; `None` removes it.
  - Epipolar candidates are stored as found (flat arrays plus an offset per target) instead of 201 fixed slots per target. The internal API of `correspondences.py` changed: `allocate_adjacency_arrays`, `match_pairs` and the matchers take an `off_arr`.
  - Matching at 40,000 targets per camera: 30.2 s → 1.24 s, memory growth 1010 → 242 MB, identical matches (`bench/limits/dense_matching.py`).
- **CI on `main`:** green on the merge commit `9b0e6f6c` (tests on Ubuntu and Windows, Python 3.11 and 3.13; ruff; wheel builds on Linux, Windows and macOS). #70 had no PR CI run before it was merged with `--admin`; its first run is that one.

### Current Branch (`feat/pipeline-extract`)
- **Extracted packages (Stage 1 of ADR-002):**
  - Created `src/openptv2/config/` (`experiment.py`, `parameter_manager.py`, `parameter_models.py`, `parameter_defaults.py`, `parameter_util.py`, `legacy_parameters.py`, `__init__.py`).
  - Created `src/openptv2/pipeline/` (`ptv.py`, `__init__.py` with `run(exp)` stub) and re-exported `run` in `src/openptv2/__init__.py`.
- **Backward-compatible deprecation shims:** Replaced the original modules in `src/openptv2/gui/` (`ptv.py`, `experiment.py`, `parameter_*.py`, `legacy_parameters.py`) with `__getattr__` shims emitting `DeprecationWarning`.
- **Packaging & tooling:**
  - Added `openptv2.config` and `openptv2.pipeline` to `[tool.setuptools] packages` in `pyproject.toml`.
  - Added temporary `[[tool.mypy.overrides]]` (`ignore_errors = true`) for `openptv2.config.*` and `openptv2.pipeline.ptv`, and typed `openptv2.pipeline.run`.
- **Documentation:** Added `GLOSSARY.md`, `docs/decisions/ADR-002-pipeline-and-context.md`, and `docs/developer_guide/pipeline-migration.md` (wired into `mkdocs.yml`).
- **Verification (as of 2026-11-30):**
  - `uv run --no-sync ruff check .`: passing (0 errors).
  - `uv run --no-sync mypy src/openptv2/`: passing (0 errors across 128 source files).
  - `uv run --no-sync pytest -m "not slow"`: 2,694 passed, 98 skipped (run outside sandbox recommended for the 5 tests that touch POSIX `shm_open` or `../postptv`).

---

## 2. Immediate Next Steps (Finish `feat/pipeline-extract` / ADR-002 Stage 1)

0. **Merge `main` into this branch** to bring in #69 and #70. Checked 2026-12-04 in a scratch worktree: it merges without conflicts (git auto-merges `tracker.py` and `tests/unit/test_correspondences.py`), and `uv run mypy src/openptv2/` stays clean (128 files). Rebuild the Cython extensions afterwards: #69 and #70 change `algorithms/`.
1. **Decouple `gui.ptv_calibration` from `openptv2.pipeline`:** `src/openptv2/pipeline/ptv.py` still imports `openptv2.gui.ptv_calibration` at module level, which loads `traits` when `openptv2.pipeline` is imported. Move or extract the headless calibration helpers so `import openptv2.pipeline` never imports `gui` or `traits`.
2. **Split `src/openptv2/pipeline/ptv.py`:** Separate into `loop.py`, `images.py`, `store.py`, and `params.py` as specified in `ADR-002` and `docs/developer_guide/pipeline-migration.md`.
3. **Implement `openptv2.pipeline.run(exp)` return value:** Resolve parameters via `_resolve_experiment_params` and return the written `RunStore | None` rather than unconditionally returning `None`.
4. **Align `config/__init__.py` & `gui/ptv.py` shim:** Export `parameter_defaults` and `legacy_parameters` from `openptv2.config`, and point `gui/ptv.py` at `openptv2.pipeline`.
5. **Run manual GUI & full local test verification:**
   - `uv run pytest` (including `tests/gui/` and shared-memory tests outside sandbox)
   - `uv run openptv2-gui test_data/test_cavity` smoke test
   - `uv run python scripts/run_fallback_tests.py`

---

## 3. Plan for the Future

### Near-Term (ADR-002 Stages 2 & 3)
- **Stage 2 — Switch internal imports:** Migrate remaining `openptv2.gui.{ptv,experiment,parameter_*}` imports in `src/openptv2/` (`plugins/`, `cli.py`, `algorithms/parameter_converters.py`, `autocalibration.py`, `holistic.py`, `recorrespond.py`, `gui/*.py`) and remaining `tests/` files to `openptv2.pipeline` and `openptv2.config`. Target: zero internal `DeprecationWarning`s.
- **Stage 3 — Remove deprecated `gui/` originals & shims:** After one release cycle with deprecation warnings, remove the `gui/` forwarding shims (or replace with clear `ModuleNotFoundError` pointers) and add a contract test verifying `openptv2.pipeline` / `openptv2.config` do not import `traits`.

### Dense scenes (past 20,000 targets per camera)
See [`docs/plans/2026-12-04-beyond-20k-targets.md`](docs/plans/2026-12-04-beyond-20k-targets.md).
- **2-D grid for the epipolar candidate search:** it scans every target in the x-range of an epipolar segment, so its cost grows with the square of the density (0.41 s at 20k targets, 1.24 s at 40k). A grid over each camera's targets would make it linear.
- **Candidate limit:** reconsider no limit only if the warning that lists reached the limit is common on well-calibrated data, and frames run with `set_candidate_limit(None)` find clearly more particles; then look at the `corr/dist` ranking first (plan, item 3).
- **Optional:** a YAML key for the candidate limit (today it is set from Python); `Frame` buffers that grow during tracking instead of being sized once per run.

### Medium-Term Architecture & Quality
- **Type `openptv2.config` and `openptv2.pipeline`:** Remove the temporary `ignore_errors = true` overrides in `pyproject.toml` and annotate `config/*` and `pipeline/*` (184 pre-existing `gui/` mypy errors).
- **Split large modules (Candidate 5):** Break up `two_phase_tracking.py`, `pyptv_gui.py`, and `autocalibration.py` into smaller single-responsibility modules.
- **Unified parameter schema (Candidate 2):** Consolidate parameter handling and validation around a single schema.
- **GUI → marimo migration:** Continue migrating interactive visualization/calibration workflows from TraitsUI/Chaco (`src/openptv2/gui/`) to marimo notebooks.
