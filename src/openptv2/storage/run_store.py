"""Unified per-run Zarr store -- Phase A of the storage redesign.

See ``docs/plans/2026-08-14-storage-formats-as-built.md`` for the legacy
per-frame ASCII formats (``*_targets``, ``rt_is.*``, ``ptv_is.*``,
``added.*``) this is designed to sit alongside, and the defects recorded
there that this module fixes:

- No bare ``except`` around a write. A failed write raises ``RunStoreError``
  instead of silently dropping a frame.
- One store-path resolver (:func:`resolve_store_path`) instead of the four
  divergent candidate-path lists the project had grown, and no cwd-relative
  paths.
- Frame keys are zero-padded consistently (``frame_000000``) so lexical and
  numeric sort agree past 5-digit frame numbers.

Per-frame groups (``targets/``, ``correspondences/``, ``linkage/``) are the
format for many concurrent writers: each frame's arrays are independent Zarr
arrays, so parallel workers can write distinct frames with no locking. The
tracker, a single sequential writer, stores its output (``linkage/``,
``quality/``) as blocks instead (see ``linkage_blocks``): ~100x fewer zarr
objects, committed atomically. Per-frame linkage still reads. ``seal()`` (see
``seal.py``) is the only code path in the project that walks the
``prev``/``next`` linkage graph; everything else reads one frame directly, or
reads the sealed ``trajectories/`` / ``traj/`` groups it produces.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Optional, Union, cast

import numpy as np
import zarr

from .linkage_blocks import BlockSet, committed_gen


def _require_group(parent: Any, name: str) -> Any:
    """Get-or-create a subgroup, retrying through the race where two
    parallel worker processes create the same group for the first time
    concurrently -- observed on Windows as a bare PermissionError on
    ``zarr.json`` (POSIX rename is atomic here; Windows file creation is
    not). Per-frame groups are the permanent write path (see module
    docstring), so this contention is expected, not exceptional."""
    for attempt in range(25):
        try:
            if name in parent:
                return parent[name]
            return parent.create_group(name)
        except Exception:
            if attempt == 24:
                # Last resort read, itself retried: a bare parent[name] here
                # can still hit the sibling worker mid-replace of zarr.json.
                return _retry(lambda: parent[name])
            time.sleep(min(0.02 * (attempt + 1), 0.3))


def _retry(write: Any, attempts: int = 25) -> Any:
    """Run ``write()``, retrying through the Windows race where two worker processes replace the same
    ``zarr.json`` at once (a bare PermissionError; POSIX rename is atomic here). ``write`` must be safe to
    repeat, so a read-modify-write reads inside it. The window (25 tries, backoff capped at 0.3 s) must
    outlast a sibling worker's whole burst of writes to the same file, not just a single replace:
    CI showed 10 tries/~0.9 s was not always enough when both workers write in a tight loop."""
    for attempt in range(attempts):
        try:
            return write()
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(min(0.02 * (attempt + 1), 0.3))


from openptv2.algorithms.tracking_frame_buf import Target, TargetArray  # noqa: E402

STORE_DIRNAME = "run.zarr"
FRAME_KEY_WIDTH = 6  # frame_000000 .. frame_999999


def _frame_key(frame: int) -> str:
    return f"frame_{frame:0{FRAME_KEY_WIDTH}d}"


def _frame_num(key: str) -> int:
    return int(key.split("_", 1)[1])


#: Length/time units per group. Calibration space is millimetres (ori files
#: and the sensor pixel size are typed in mm); time is integer frames.
#: Targets are raw sensor pixels; everything reconstructed is mm until
#: seal() rescales the flat trajectory cache to metres (×0.001).
_GROUP_UNITS = {
    "targets": {"x_units": "pixel", "y_units": "pixel"},
    "correspondences": {"pos_units": "mm"},
    "linkage": {"pos_units": "mm", "time_units": "frame"},
    "traj": {"first_units": "frame", "last_units": "frame"},
    "quality": {"ghost_units": "1"},
    "calibrations": {"units": "mm"},
    "particle_table": {"xyz_units": "mm", "time_units": "frame"},
}


def resolve_store_path(experiment_root: Union[str, Path]) -> Path:
    """Compute the ``run.zarr`` path for an experiment, the one place this
    project should do so.

    Accepts the experiment root, its ``res/`` directory, or the store path
    itself, and always returns an absolute-relative-to-input path -- never a
    cwd-relative ``Path("res/run.zarr")``.
    """
    root = Path(experiment_root)
    if root.name == STORE_DIRNAME:
        return root
    if root.name == "res":
        return root / STORE_DIRNAME
    return root / "res" / STORE_DIRNAME


class AmbiguousStoreError(ValueError):
    """A folder's run YAMLs name different stores; say which YAML is meant."""


#: The run YAMLs of an experiment folder (as ``Experiment`` collects them).
RUN_YAML_GLOB = "*parameters_*.yaml"


def _is_yaml(path: Path) -> bool:
    return path.suffix.lower() in (".yaml", ".yml") and path.is_file()


def _named_store(yaml_path: Path, section: str = "output") -> Optional[Path]:
    """The store a YAML names in ``output.store`` (or ``input.store``), relative
    to the YAML's folder (absolute allowed), or None if it names none. The YAML
    is the run's only source of truth (docs/plans/archive/2026-12-04-yaml-source-of-truth.md)."""
    import yaml

    data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    sec = data.get(section) if isinstance(data, dict) else None
    name = sec.get("store") if isinstance(sec, dict) else None
    if name is None:
        return None
    if not str(name).endswith(".zarr"):
        raise ValueError(
            f"{Path(yaml_path).name}: {section}.store must name a .zarr store, got {name!r}"
        )
    path = Path(str(name))
    return path if path.is_absolute() else Path(yaml_path).parent / path


def input_store(yaml_path: Union[str, Path]) -> Optional[Path]:
    """The store a YAML's tracking reads its sequence results from
    (``input.store``), or None when it names none or names its own output
    store: then tracking reads the output store, as always."""
    yaml_path = Path(yaml_path)
    if not _is_yaml(yaml_path):
        return None
    named = _named_store(yaml_path, "input")
    if named is None or named.resolve() == store_target(yaml_path).resolve():
        return None
    return named


#: What a tracking run writes (or a sequence run makes stale): left out when a
#: store's sequence results are copied into another store.
TRACKING_GROUPS = (
    "linkage", "traj", "trajectories", "particle_table", "quality", "obs", "psigma",
    "correspondences_aligned",
)


def seed_store(source: Union[str, Path], target: Union[str, Path]) -> dict:
    """Replace ``target`` with a copy of ``source``'s sequence results (targets,
    correspondences, calibrations, stats; no tracking results), for a tracking
    run of a YAML with ``input.store``. The copy is made beside ``target`` and
    swapped in, so a failure leaves ``target`` as it was; ``source`` is only
    read. The copied run records are marked ``from_input_store``. Returns what
    was copied (for the run log)."""
    import shutil

    source, target = Path(source), Path(target)
    if not source.is_dir():
        raise RunStoreError(f"input store {source} does not exist")
    tmp = target.with_name(f".{target.name}.seeding")
    old = target.with_name(f".{target.name}.replaced")
    for leftover in (tmp, old):
        if leftover.exists():
            shutil.rmtree(leftover)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source, tmp,
        ignore=lambda folder, names: [n for n in names if Path(folder) == source and n in TRACKING_GROUPS],
    )
    try:
        copy = RunStore(tmp, mode="a")
        meta = copy.root["meta"]
        runs = [dict(r, from_input_store=str(source)) for r in meta.attrs.get("plugin_runs", [])]
        seeded = {
            "store": str(source),
            "sequence_runs": [r.get("run_id") for r in runs if r.get("stage") in ("sequence", "correspondence")],
        }
        meta.attrs.update({"plugin_runs": runs, "sealed": False, "source_hash": None, "seeded_from": seeded})
        del copy
        if target.exists():
            target.rename(old)
        tmp.rename(target)
    except BaseException:
        if old.exists() and not target.exists():
            old.rename(target)
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    shutil.rmtree(old, ignore_errors=True)
    return seeded


def _default_store(folder: Path) -> Path:
    """Where a YAML without ``output.store`` keeps its results, as before the
    key existed: an existing store of the folder, else ``res/run.zarr``."""
    return _legacy_existing_store(folder) or resolve_store_path(folder)


def _folder_store(folder: Path) -> Optional[Path]:
    """The store of a folder's runs when one of its YAMLs names a store: the one
    they all resolve to; different ones raise AmbiguousStoreError. None when no
    YAML names a store (then the folder behaves as before)."""
    yamls = sorted(folder.glob(RUN_YAML_GLOB))
    named = {y: _named_store(y) for y in yamls}
    if all(v is None for v in named.values()):
        return None
    effective = {y: (v if v is not None else _default_store(folder)) for y, v in named.items()}
    if len(set(effective.values())) == 1:
        return next(iter(effective.values()))
    listing = "; ".join(f"{y.name} -> {p}" for y, p in effective.items())
    raise AmbiguousStoreError(
        f"the run YAMLs in {folder} name different output stores ({listing}); "
        "give the YAML of the run you mean instead of the folder"
    )


def store_target(root: Union[str, Path]) -> Path:
    """The store path for ``root`` (a YAML, a folder of run YAMLs, a ``.zarr``
    path, or an experiment root): what ``RunStore.open`` opens or creates."""
    root = Path(root)
    if root.suffix == ".zarr":
        return root
    if _is_yaml(root):
        return _named_store(root) or _default_store(root.parent)
    if root.is_dir():
        named = _folder_store(root)
        if named is not None:
            return named
    return _legacy_existing_store(root) or resolve_store_path(root)


def default_store_name(folder: Union[str, Path]) -> str:
    """The ``output.store`` value that keeps a YAML in ``folder`` where it was:
    its existing store, else ``res/run.zarr``; relative to the folder."""
    folder = Path(folder)
    return _default_store(folder).relative_to(folder).as_posix()


def find_existing_store(experiment_root: Union[str, Path]) -> Optional[Path]:
    """The existing run store for ``experiment_root``, or None.

    ``experiment_root`` may be a run YAML (its ``output.store``), a folder of
    run YAMLs (the store they name; AmbiguousStoreError if they name different
    ones), a ``.zarr`` path, or an experiment root as before.
    """
    root = Path(experiment_root)
    if root.suffix == ".zarr":
        return root if root.exists() else None
    if _is_yaml(root):
        named = _named_store(root)
        if named is not None:
            return named if named.exists() else None
        return _legacy_existing_store(root.parent)
    if root.is_dir():
        named = _folder_store(root)
        if named is not None:
            return named if named.exists() else None
    return _legacy_existing_store(root)


def _legacy_existing_store(experiment_root: Union[str, Path]) -> Optional[Path]:
    """Return the path of an existing run store for this experiment, or None.

    Checks the canonical ``<root>/res/run.zarr`` first, then the legacy
    ``<root>/run.zarr`` location used by shipped dataset fixtures (which must
    survive test copies that exclude ``res*`` directories).

    When several candidates exist, prefers one that actually holds frames:
    test suites that run experiments in place can leave behind an empty or
    stale ``res/run.zarr`` next to the shipped fixture store, and picking it
    blindly would read/write the wrong data.
    """
    root = Path(experiment_root)
    candidates = [resolve_store_path(root), root / STORE_DIRNAME]
    if root.name == "res":
        candidates.append(root.parent / STORE_DIRNAME)
    existing = [cand for cand in candidates if cand.exists()]
    if not existing:
        return None

    def _has_frames(path: Path) -> bool:
        try:
            return len(RunStore(path, mode="r").frames()) > 0
        except Exception:
            return False

    for cand in existing:
        if _has_frames(cand):
            return cand
    return existing[0]


def seen_mask(cam_ids: np.ndarray) -> np.ndarray:
    """(N, C) bool: the single definition of "seen" (camera target id >= 0), for
    callers that already hold the camera-id columns of a frame (``RunStore.read_seen``
    uses it too)."""
    return np.asarray(cam_ids) >= 0


def _digest(arr: np.ndarray) -> bytes:
    """Cheap content digest of an array (shape and dtype included)."""
    import hashlib

    a = np.ascontiguousarray(arr)
    h = hashlib.blake2b(a.tobytes(), digest_size=16)
    h.update(repr((a.shape, str(a.dtype))).encode())
    return h.digest()


def _put_array(group: Any, name: str, data: np.ndarray) -> None:
    """Write ``data`` as array ``name``. An existing array of the same shape and dtype is overwritten in
    place (one chunk write); creating it anew deletes and recreates its files, which costs several times more.

    The whole operation retries via :func:`_retry`: creating an array also
    rewrites the parent group's ``zarr.json`` (children list), so two workers
    creating arrays in the same group at once race on that file exactly like
    the meta writes do — observed on Windows as PermissionError from
    ``create_array`` in `write_targets`. Repeating is safe: the in-place path
    rewrites the same data, the create path uses ``overwrite=True``."""

    def _once() -> None:
        if data.size:
            try:
                arr = group[name]
            except KeyError:
                arr = None
            if arr is not None and arr.shape == data.shape and arr.dtype == data.dtype:
                arr[...] = data
                return
        group.create_array(name, data=data, overwrite=True)

    _retry(_once)


class RunStoreError(RuntimeError):
    """A RunStore operation failed.

    Raised, never swallowed: the legacy dual-write path silently dropped
    Zarr writes on any exception (``tracking_frame_buf.py`` ``write_path_frame``
    wraps its Zarr mirror in a bare ``except: pass``), which let a run lose
    frames while reporting success. RunStore does not repeat that mistake.
    """


class RunStore:
    """Single Zarr store for one PTV run.

    Holds detected targets, 3D correspondences, tracking linkage, and (once
    :func:`openptv2.storage.seal.seal` has run) the trajectory index and the
    flat trajectory cache. Also holds a per-frame statistics manifest so
    "how many tracers", "which camera drops out of quadruplets", etc. can be
    answered without reading bulk data.
    """

    _GROUPS = (
        "targets",
        "correspondences",
        "linkage",
        "traj",
        "trajectories",
        "stats",
        "meta",
        "calibrations",
    )

    def __init__(self, store_path: Union[str, Path], mode: str = "a"):
        self.store_path = Path(store_path)
        # Coarse in-process lock: parallel tracking stages, chunked workers
        # and GUI viewers share one RunStore instance across threads, and
        # zarr's directory listing is not atomic w.r.t. concurrent writes
        # (frames can be listed while still partial, and .partial temp
        # objects leak into group listings). Serializing every public call
        # through one re-entrant lock makes each operation atomic; the lock
        # granularity is per-frame-array, so throughput stays I/O-bound.
        self._lock = threading.RLock()
        # digest of the last targets/correspondences array this process read or wrote, per key: tracking
        # re-saves every frame's targets and points unchanged, and an identical write is skipped
        self._clean: dict[tuple, bytes] = {}
        # linkage held in memory during a tracking pass (see deferred_linkage): name -> frame -> columns
        self._pending_links: Optional[dict[str, dict[int, dict[str, np.ndarray]]]] = None
        self._bs: dict[str, BlockSet] = {}  # linkage name -> blocks ('' = quality)
        self.root: Any
        if mode in ("a", "w", "r+"):
            # Two parallel worker processes racing to create the same store
            # both see it absent and both try to create the root group: the
            # loser gets "a group exists" or a Windows PermissionError on
            # meta/zarr.json while the winner's metadata is mid-replace —
            # not real failures, the store is being created, just re-open
            # it (retrying the whole open, reads included).
            for attempt in range(25):
                try:
                    try:
                        self.root = zarr.open_group(str(self.store_path), mode=cast(Any, mode))
                    except Exception:
                        self.root = zarr.open_group(str(self.store_path), mode="r+")
                    break
                except Exception as exc:
                    if attempt == 24:
                        raise RunStoreError(
                            f"Failed to open run store at {self.store_path!s} "
                            f"(mode={mode!r}): {exc}"
                        ) from exc
                    time.sleep(min(0.02 * (attempt + 1), 0.3))
        else:
            try:
                self.root = zarr.open_group(str(self.store_path), mode=cast(Any, mode))
            except Exception as exc:
                raise RunStoreError(
                    f"Failed to open run store at {self.store_path!s} (mode={mode!r}): {exc}"
                ) from exc

        if mode in ("w", "w-", "a", "r+"):
            for name in self._GROUPS:
                _require_group(self.root, name)

            def _init_meta() -> None:
                # Two parallel workers can both see the attrs as unset and
                # race the same rename-into-place zarr.json write; on
                # Windows that raises WinError 5 (not POSIX-atomic here).
                # The attrs are idempotent, and the schema check re-reads
                # inside the retry, so retry-and-ignore is correct.
                meta = self.root["meta"]
                if "schema_version" in meta.attrs:
                    return
                meta.attrs["schema_version"] = 1
                meta.attrs["sealed"] = False
                meta.attrs["source_hash"] = None
                meta.attrs["raw_units"] = "mm"  # matches legacy ASCII (rt_is/ptv_is)
                meta.attrs["trajectories_units"] = "m"  # matches flowtracks
                # Calibration space anchor: ori files and the sensor
                # pixel size are typed in millimetres, time in frames.
                meta.attrs["length_unit"] = "mm"
                meta.attrs["time_unit"] = "frame"
                for _gname, _u in _GROUP_UNITS.items():
                    if _gname in self.root:
                        self.root[_gname].attrs.update(_u)

            _retry(_init_meta)

        self._wrap_public_methods_with_lock()

    def _wrap_public_methods_with_lock(self) -> None:
        """Bind every public method through ``self._lock`` (see __init__)."""
        for name in dir(type(self)):
            if name.startswith("_"):
                continue
            attr = getattr(type(self), name)
            if isinstance(attr, (classmethod, staticmethod, property)):
                continue
            if not callable(attr):
                continue

            def make_locked(fn):
                # Stored as an instance attribute, so Python will NOT bind
                # self automatically -- inject it from the closure.
                def locked(*args, **kwargs):
                    with self._lock:
                        return fn(self, *args, **kwargs)

                locked.__name__ = getattr(fn, "__name__", "locked")
                return locked

            setattr(self, name, make_locked(attr))

    @classmethod
    def open(cls, experiment_root: Union[str, Path], mode: str = "a") -> "RunStore":
        """Open the run store for an experiment, creating it if needed.

        Prefers an EXISTING store found under the experiment root (canonical
        ``res/run.zarr`` or fixture-style ``<root>/run.zarr``) so every entry
        point -- GUI, batch, plugins -- converges on the same data; only when
        none exists is a fresh store created at the canonical location.

        ``experiment_root`` may also be a run YAML: the store its
        ``output.store`` names (see ``find_existing_store``).
        """
        if mode != "w":
            existing = find_existing_store(experiment_root)
            if existing is not None:
                return cls(existing, mode=mode)
        return cls(store_target(experiment_root), mode=mode)

    # -- meta -----------------------------------------------------------

    @property
    def meta(self) -> dict:
        return dict(self.root["meta"].attrs)

    @property
    def sealed(self) -> bool:
        return bool(self.root["meta"].attrs.get("sealed", False))

    def _mark_unsealed(self) -> None:
        """Any write to targets/correspondences/linkage invalidates the seal.

        Called on every write, so under parallel workers this is the
        hottest path racing on meta/zarr.json -- retry like
        :func:`_require_group`, not just the one-time init write.
        """
        def _unseal() -> None:
            meta = self.root["meta"]
            if not meta.attrs.get("sealed"):
                return
            meta.attrs["sealed"] = False

        _retry(_unseal)

    # -- targets ----------------------------------------------------------

    @staticmethod
    def _targets_to_array(targets: Any) -> np.ndarray:
        if isinstance(targets, np.ndarray):
            return np.asarray(targets, dtype=np.float64)
        arr = np.zeros((len(targets), 8), dtype=np.float64)
        for i, t in enumerate(targets):
            if not isinstance(t, Target):
                raise RunStoreError(
                    f"write_targets expects Target instances or an (N,8) ndarray, "
                    f"got {type(t)!r} at index {i}"
                )
            arr[i] = [t.pnr(), t.x(), t.y(), t.n, t.nx, t.ny, t.sumg, t.tnr()]
        return arr

    def write_targets(self, cam: int, frame: int, targets: Any) -> None:
        """Write detected 2D targets for one camera/frame.

        ``targets``: a ``TargetArray``/list of ``Target``, or an ``(N, 8)``
        ndarray of ``[pnr, x, y, n, nx, ny, sumg, tnr]``.
        """
        arr = self._targets_to_array(targets)
        key = ("t", cam, frame)
        digest = _digest(arr)
        if self._clean.get(key) == digest:
            return
        cam_group = _require_group(self.root["targets"], f"cam_{cam}")
        try:
            _put_array(cam_group, _frame_key(frame), arr)
            self._clean[key] = digest
        except Exception as exc:
            raise RunStoreError(
                f"Failed to write targets for cam={cam} frame={frame}: {exc}"
            ) from exc
        self._mark_unsealed()

    def read_targets(self, cam: int, frame: int) -> TargetArray:
        key = f"targets/cam_{cam}/{_frame_key(frame)}"
        try:
            raw = np.asarray(self.root[key])
        except KeyError:
            raise RunStoreError(
                f"No targets stored for cam={cam} frame={frame}"
            ) from None
        self._clean[("t", cam, frame)] = _digest(raw)
        tarr = TargetArray(len(raw))
        for i, row in enumerate(raw):
            tarr[i].set_pnr(int(row[0]))
            tarr[i].set_pos((row[1], row[2]))
            tarr[i].set_pixel_counts(int(row[3]), int(row[4]), int(row[5]))
            tarr[i].set_sum_grey_value(int(row[6]))
            tarr[i].set_tnr(int(row[7]))
        return tarr

    def has_targets(self, cam: int, frame: int) -> bool:
        return f"targets/cam_{cam}/{_frame_key(frame)}" in self.root

    def num_targets(self, cam: int, frame: int) -> int:
        """Number of targets stored for cam/frame (0 if none), from the array's
        shape: nothing is read, unlike ``read_targets``."""
        key = f"targets/cam_{cam}/{_frame_key(frame)}"
        return int(self.root[key].shape[0]) if key in self.root else 0

    # -- plugin runs: what produced the results ------------------------------

    def record_plugin_run(self, record: dict) -> None:
        """Append one plugin run's record (plugin, version, parameters, ...) to
        ``meta.attrs["plugin_runs"]``. It describes the data, it doesn't change
        it, so the store's seal is left as it is."""
        def append() -> None:
            meta = _require_group(self.root, "meta")
            runs = list(meta.attrs.get("plugin_runs", []))  # read again on a retry: another worker may have written
            runs.append(dict(record))
            meta.attrs["plugin_runs"] = runs

        _retry(append)

    def read_plugin_runs(self) -> list[dict]:
        """The plugin run records, oldest first (empty if none)."""
        if "meta" not in self.root:
            return []
        return [dict(r) for r in self.root["meta"].attrs.get("plugin_runs", [])]

    def target_cameras(self) -> list[int]:
        grp = self.root["targets"]
        return sorted(
            int(k.split("_", 1)[1]) for k in grp.keys() if k.startswith("cam_")
        )

    # -- correspondences ----------------------------------------------------

    def write_correspondences(
        self, frame: int, pos_3d: np.ndarray, cam_target_ids: np.ndarray
    ) -> None:
        """``pos_3d``: (N,3) mm. ``cam_target_ids``: (N,C) int, -1 = not seen."""
        pos_3d = np.asarray(pos_3d, dtype=np.float64)
        cam_target_ids = np.asarray(cam_target_ids, dtype=np.int32)
        if pos_3d.shape[0] != cam_target_ids.shape[0]:
            raise RunStoreError(
                f"correspondences row-count mismatch for frame {frame}: "
                f"pos has {pos_3d.shape[0]}, cam_target_ids has {cam_target_ids.shape[0]}"
            )
        combined = np.hstack([pos_3d, cam_target_ids.astype(np.float64)])
        key = ("c", frame)
        digest = _digest(combined)
        if self._clean.get(key) == digest:
            return
        if self._rewrites_aligned_view(frame, pos_3d, cam_target_ids):
            return  # a tracker handing back the rows it read (the aligned view): keep the measured ones
        try:
            _put_array(self.root["correspondences"], _frame_key(frame), combined)
            self._clean[key] = digest
        except Exception as exc:
            raise RunStoreError(
                f"Failed to write correspondences for frame {frame}: {exc}"
            ) from exc
        self._drop_aligned_frame(frame)  # an aligned copy of the old rows no longer matches
        self._mark_unsealed()

    # -- aligned positions (an overlay: the measured positions are never overwritten) --

    _ALIGNED = "correspondences_aligned"

    def write_aligned_positions(self, frame: int, pos_3d: np.ndarray) -> None:
        """Store aligned positions (N,3) mm for ``frame``. ``read_correspondences`` then returns them in place
        of the measured ones (``raw=True`` returns the measured ones); the cam ids are unchanged."""
        pos_3d = np.asarray(pos_3d, dtype=np.float64)
        n = self._raw_rows(frame)
        if pos_3d.shape != (n, 3):
            raise RunStoreError(
                f"aligned positions for frame {frame} must be ({n}, 3), got {pos_3d.shape}"
            )
        _put_array(_require_group(self.root, self._ALIGNED), _frame_key(frame), pos_3d)
        self._mark_unsealed()

    def _rewrites_aligned_view(self, frame: int, pos_3d: np.ndarray, cam_ids: np.ndarray) -> bool:
        """True if ``pos_3d``/``cam_ids`` are exactly what ``read_correspondences`` returns for ``frame`` while an
        aligned copy exists: writing them would only copy the aligned positions over the measured ones."""
        if self._ALIGNED not in self.root:
            return False
        try:
            al = np.asarray(self.root[f"{self._ALIGNED}/{_frame_key(frame)}"])
            raw = np.asarray(self.root[f"correspondences/{_frame_key(frame)}"])
        except KeyError:
            return False
        return (
            al.shape == pos_3d.shape
            and raw.shape[0] == cam_ids.shape[0]
            and np.array_equal(al, pos_3d)
            and np.array_equal(raw[:, 3:].astype(np.int32), cam_ids)
        )

    def has_aligned_positions(self) -> bool:
        return self._ALIGNED in self.root and len(list(self.root[self._ALIGNED].keys())) > 0

    def clear_aligned_positions(self) -> None:
        """Remove every aligned position: ``read_correspondences`` returns the measured positions again."""
        if self._ALIGNED in self.root:
            del self.root[self._ALIGNED]
            self._mark_unsealed()

    def _raw_rows(self, frame: int) -> int:
        try:
            return int(self.root[f"correspondences/{_frame_key(frame)}"].shape[0])
        except KeyError:
            raise RunStoreError(f"No correspondences stored for frame {frame}") from None

    def _drop_aligned_frame(self, frame: int) -> None:
        if self._ALIGNED in self.root:
            try:
                del self.root[f"{self._ALIGNED}/{_frame_key(frame)}"]
            except KeyError:
                pass

    def read_correspondences(
        self, frame: int, raw: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(pos (N,3) mm, cam_ids (N,C))``. Aligned positions, when stored for this frame (and they still fit
        the rows), replace the measured ones unless ``raw=True``."""
        pos, ids = self._read_correspondences_raw(frame)
        if raw or self._ALIGNED not in self.root:
            return pos, ids
        try:
            al = np.asarray(self.root[f"{self._ALIGNED}/{_frame_key(frame)}"])
        except KeyError:
            return pos, ids
        if al.shape != pos.shape:
            return pos, ids
        return al, ids

    def _read_correspondences_raw(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        key = f"correspondences/{_frame_key(frame)}"
        try:
            data = np.asarray(self.root[key])
        except KeyError:
            raise RunStoreError(
                f"No correspondences stored for frame {frame}"
            ) from None
        self._clean[("c", frame)] = _digest(data)
        if data.ndim == 1:
            # A zero-particle frame stored as a flat (0,) array (e.g. by a
            # caller that wrote np.empty(0) instead of np.empty((0, 3 + C)) --
            # observed on real data with a particle-count ramp-up at the
            # sequence start) instead of the usual (N, 3+C) shape. There are
            # no rows to slice into pos/cam_ids either way; cam_ids' column
            # count (num_cams) is unrecoverable from an empty array, but N=0
            # means no caller actually iterates its columns.
            return np.empty((0, 3)), np.empty((0, 0), dtype=np.int32)
        return data[:, :3], data[:, 3:].astype(np.int32)

    def has_correspondences(self, frame: int) -> bool:
        return f"correspondences/{_frame_key(frame)}" in self.root

    def _blocks(self, group_path: str) -> Optional[BlockSet]:
        """BlockSet of an existing group, cached; None if the group is absent."""
        if group_path not in self.root:
            return None
        bs = self._bs.get(group_path)
        if bs is None:
            bs = self._bs[group_path] = BlockSet(self.root[group_path])
        return bs

    def _block_mode(self, group_path: str) -> Optional[BlockSet]:
        """The BlockSet if the group already holds committed blocks (then every
        new write goes to blocks so the newest generation always wins)."""
        bs = self._blocks(group_path)
        return bs if bs is not None and committed_gen(bs.group) > 0 else None

    def _drop_per_frame(self, group_path: str, frames: list[int]) -> None:
        """Best-effort removal of legacy per-frame entries a committed block now
        shadows (re-tracking over an older store). Runs AFTER the commit, so an
        interruption only leaves harmless, already-shadowed data behind."""
        if group_path not in self.root:
            return
        grp = self.root[group_path]
        for f in frames:
            key = _frame_key(f)
            try:
                if key in grp:
                    del grp[key]
            except Exception:
                pass

    def write_point_quality(self, frame: int, ghost_prob: np.ndarray) -> None:
        """Per-point ghost probability (N,) from ray convergence, row-aligned with
        the correspondences of ``frame`` (openptv2.point_quality, plan A10)."""
        ghost_prob = np.asarray(ghost_prob, dtype=np.float32).reshape(-1)
        try:
            bs = self._block_mode("quality")
            if bs is not None:
                bs.write([frame], {"ghost": [ghost_prob]})
            else:
                _require_group(self.root, "quality").create_array(
                    _frame_key(frame), data=ghost_prob, overwrite=True
                )
        except Exception as exc:
            raise RunStoreError(
                f"Failed to write point quality for frame {frame}: {exc}"
            ) from exc
        self._mark_unsealed()

    def write_point_quality_many(
        self, frames: list[int], ghost_prob: list[np.ndarray]
    ) -> None:
        """Whole-run point quality as blocks (see ``linkage_blocks``)."""
        cols = {
            "ghost": [np.asarray(g, dtype=np.float32).reshape(-1) for g in ghost_prob]
        }
        try:
            _require_group(self.root, "quality")
            self._blocks("quality").write(list(frames), cols)  # type: ignore[union-attr]
            self._drop_per_frame("quality", list(frames))
        except Exception as exc:
            raise RunStoreError(
                f"Failed to write point quality for {len(frames)} frames: {exc}"
            ) from exc
        self._mark_unsealed()

    def read_point_quality(self, frame: int) -> np.ndarray | None:
        """Ghost probability per point of ``frame``, or None if never computed."""
        bs = self._blocks("quality")
        if bs is not None:
            cols = bs.read(frame)
            if cols is not None:
                return cols["ghost"]
        key = f"quality/{_frame_key(frame)}"
        if key in self.root:
            return np.asarray(self.root[key], dtype=np.float32)
        return None

    def write_rcm(self, frame: int, rcm: np.ndarray) -> None:
        """Per-point ray-miss residual ``rcm`` (mm, shape (N,)), row-aligned
        with the correspondences of ``frame``."""
        rcm_arr = np.asarray(rcm, dtype=np.float32).reshape(-1)
        try:
            _require_group(self.root, "rcm").create_array(
                _frame_key(frame), data=rcm_arr, overwrite=True
            )
        except Exception as exc:
            raise RunStoreError(
                f"Failed to write rcm for frame {frame}: {exc}"
            ) from exc
        self._mark_unsealed()

    def read_rcm(self, frame: int) -> np.ndarray | None:
        """Per-point ray-miss residual (mm) for ``frame``, or None if absent."""
        if "rcm" not in self.root:
            return None
        try:
            return np.asarray(self.root["rcm"][_frame_key(frame)], dtype=np.float32)
        except KeyError:
            return None

    def write_observations(self, frame: int, obs: np.ndarray) -> None:
        """Per-point, per-camera observation actually used to place the points of ``frame``.

        ``obs`` has shape (N, C, 4), row-aligned with the correspondences of ``frame``:
        ``[x_px, y_px, var_px2, n_share]``. ``(x_px, y_px)`` is the pixel position the point used in
        that camera (the blob centre, or a corrected centre when a blob is shared), ``var_px2`` the
        variance of that position in px^2 (NaN = camera not used), ``n_share`` the number of
        particles in the blob (1 = alone, 0 = camera not used).
        """
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise RunStoreError(f"observations must have shape (N, C, 4), got {arr.shape}")
        try:
            _require_group(self.root, "obs").create_array(
                _frame_key(frame), data=arr, overwrite=True
            )
        except Exception as exc:
            raise RunStoreError(
                f"Failed to write observations for frame {frame}: {exc}"
            ) from exc
        self._mark_unsealed()

    def read_observations(self, frame: int) -> np.ndarray | None:
        """(N, C, 4) observations of ``frame`` (see :meth:`write_observations`), or None."""
        if "obs" not in self.root:
            return None
        try:
            return np.asarray(self.root["obs"][_frame_key(frame)], dtype=np.float32)
        except KeyError:
            return None

    def has_observations(self, frame: int) -> bool:
        return "obs" in self.root and _frame_key(frame) in self.root["obs"]

    def write_point_sigma(self, frame: int, sigma: np.ndarray) -> None:
        """Position uncertainty (mm, shape (N,)) of every point of ``frame``, row-aligned with its correspondences."""
        arr = np.asarray(sigma, dtype=np.float32).reshape(-1)
        try:
            _require_group(self.root, "psigma").create_array(_frame_key(frame), data=arr, overwrite=True)
        except Exception as exc:
            raise RunStoreError(f"Failed to write point sigma for frame {frame}: {exc}") from exc
        self._mark_unsealed()

    def read_point_sigma(self, frame: int) -> np.ndarray | None:
        """Position uncertainty (mm) of the points of ``frame``, or None if never written."""
        if "psigma" not in self.root:
            return None
        try:
            return np.asarray(self.root["psigma"][_frame_key(frame)], dtype=np.float32)
        except KeyError:
            return None

    def read_seen(self, frame: int) -> np.ndarray:
        """(N, C) bool mask: 3D point really seen in camera (cam id >= 0).

        Single definition of "seen" for all readers (tracking, viz, QC).
        Do NOT re-derive it per reader and do NOT mark "missing" with NaN
        inside pixel arrays: any later nan_to_num silently un-marks it
        (two_phase bug 2, plan step 3). Raises RunStoreError when the frame
        has no correspondences.
        """
        key = f"correspondences/{_frame_key(frame)}"
        try:
            data = np.asarray(self.root[key])
        except KeyError:
            raise RunStoreError(
                f"No correspondences stored for frame {frame}"
            ) from None
        if data.ndim == 1:
            return np.empty((0, 0), dtype=bool)
        return seen_mask(data[:, 3:])

    # -- linkage --------------------------------------------------------

    def deferred_linkage(self):
        """Context manager: linkage writes inside it are held in memory and written once, as blocks, when it
        ends. A tracking pass writes one frame at a time, and every write costs several array operations in
        zarr; one block write per run replaces them. Reads inside the context see the held frames first.
        Nested use joins the outer context."""
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            if self._pending_links is not None:
                yield self
                return
            self._pending_links = {}
            try:
                yield self
            finally:
                pending, self._pending_links = self._pending_links, None
                for name, frames in pending.items():
                    self._flush_pending(name, frames)

        return _ctx()

    def _flush_pending(self, name: str, frames: dict[int, dict[str, np.ndarray]]) -> None:
        order = sorted(frames)
        with_prio = [f for f in order if "prio" in frames[f]]
        if len(with_prio) not in (0, len(order)):      # mixed: keep the plain per-frame path
            for f in order:
                c = frames[f]
                self.write_linkage(f, c["prev"], c["next"], c["pos"], name=name, prio=c.get("prio"))
            return
        self.write_linkage_many(
            order,
            [(frames[f]["prev"], frames[f]["next"]) for f in order],
            [frames[f]["pos"] for f in order],
            name=name,
            prio=[frames[f]["prio"] for f in order] if with_prio else None,
        )

    def write_linkage(
        self,
        frame: int,
        prev_ids: np.ndarray,
        next_ids: np.ndarray,
        pos_3d: np.ndarray,
        name: str = "ptv_is",
        prio: Optional[np.ndarray] = None,
    ) -> None:
        """``prio``: optional per-particle priority column. The legacy
        ``res/added.*`` stream is actually the tracker's *prio* output
        (``default_naming['prio'] = 'res/added'``, ``tracker.py:14-18``), a
        6-column file (``prev next x y z prio``), not a second 5-column
        linkage pass -- confirmed by round-tripping ``test_data/test_cavity``.
        """
        prev_ids = np.asarray(prev_ids, dtype=np.int32)
        next_ids = np.asarray(next_ids, dtype=np.int32)
        pos_3d = np.asarray(pos_3d, dtype=np.float64)
        n = pos_3d.shape[0]
        if prev_ids.shape[0] != n or next_ids.shape[0] != n:
            raise RunStoreError(
                f"linkage row-count mismatch for frame {frame} ({name}): "
                f"prev={prev_ids.shape[0]} next={next_ids.shape[0]} pos={n}"
            )
        if self._pending_links is not None:
            held = {"prev": prev_ids.copy(), "next": next_ids.copy(), "pos": pos_3d.copy()}
            if prio is not None:
                held["prio"] = np.array(prio, dtype=np.int32)
            self._pending_links.setdefault(name, {})[int(frame)] = held
            self._mark_unsealed()
            return
        try:
            bs = self._block_mode(f"linkage/{name}")
            if bs is not None:
                cols = {"prev": [prev_ids], "next": [next_ids], "pos": [pos_3d]}
                if prio is not None:
                    cols["prio"] = [np.asarray(prio, dtype=np.int32)]
                bs.write([frame], cols)
                self._mark_unsealed()
                return
            fg = _require_group(
                _require_group(self.root["linkage"], name), _frame_key(frame)
            )
            _put_array(fg, "prev", prev_ids)
            _put_array(fg, "next", next_ids)
            _put_array(fg, "pos", pos_3d)
            if prio is not None:
                _put_array(fg, "prio", np.asarray(prio, dtype=np.int32))
        except Exception as exc:
            raise RunStoreError(
                f"Failed to write linkage '{name}' for frame {frame}: {exc}"
            ) from exc
        self._mark_unsealed()

    def write_linkage_many(
        self,
        frames: list[int],
        linkage: list[tuple[np.ndarray, np.ndarray]],
        pos_3d: list[np.ndarray],
        name: str = "ptv_is",
        prio: Optional[list[np.ndarray]] = None,
    ) -> None:
        """Write many frames of linkage as blocks, committed by one attribute
        write (see ``linkage_blocks``): a halted write leaves the previous
        linkage intact. ``prio``: optional per-frame priority columns."""
        cols: dict[str, list[np.ndarray]] = {"prev": [], "next": [], "pos": []}
        for f, (prv, nxt), pos in zip(frames, linkage, pos_3d):
            prv = np.asarray(prv, dtype=np.int32)
            nxt = np.asarray(nxt, dtype=np.int32)
            pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
            if prv.shape[0] != pos.shape[0] or nxt.shape[0] != pos.shape[0]:
                raise RunStoreError(
                    f"linkage row-count mismatch for frame {f} ({name}): "
                    f"prev={prv.shape[0]} next={nxt.shape[0]} pos={pos.shape[0]}"
                )
            cols["prev"].append(prv)
            cols["next"].append(nxt)
            cols["pos"].append(pos)
        if prio is not None:
            cols["prio"] = [np.asarray(p, dtype=np.int32) for p in prio]
        try:
            _require_group(self.root["linkage"], name)
            self._blocks(f"linkage/{name}").write(list(frames), cols)  # type: ignore[union-attr]
            self._drop_per_frame(f"linkage/{name}", list(frames))
        except Exception as exc:
            raise RunStoreError(
                f"Failed to write linkage '{name}' for {len(frames)} frames: {exc}"
            ) from exc
        self._mark_unsealed()

    def read_linkage(
        self, frame: int, name: str = "ptv_is"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        held = self._held(name, frame)
        if held is not None:
            return held["prev"], held["next"], held["pos"]
        bs = self._blocks(f"linkage/{name}")
        if bs is not None:
            cols = bs.read(frame)
            if cols is not None:
                return cols["prev"], cols["next"], cols["pos"]
        key = f"linkage/{name}/{_frame_key(frame)}"
        try:
            fg = self.root[key]
            return np.asarray(fg["prev"]), np.asarray(fg["next"]), np.asarray(fg["pos"])
        except KeyError:
            raise RunStoreError(
                f"No linkage '{name}' stored for frame {frame}"
            ) from None

    def _held(self, name: str, frame: int) -> Optional[dict[str, np.ndarray]]:
        if self._pending_links is None:
            return None
        return self._pending_links.get(name, {}).get(int(frame))

    def read_prio(self, frame: int, name: str = "ptv_is") -> Optional[np.ndarray]:
        held = self._held(name, frame)
        if held is not None:
            return held.get("prio")
        bs = self._blocks(f"linkage/{name}")
        if bs is not None:
            cols = bs.read(frame)
            if cols is not None:
                return cols.get("prio")
        key = f"linkage/{name}/{_frame_key(frame)}"
        try:
            return np.asarray(self.root[key]["prio"])
        except KeyError:
            return None

    def has_linkage(self, frame: int, name: str = "ptv_is") -> bool:
        if self._held(name, frame) is not None:
            return True
        bs = self._blocks(f"linkage/{name}")
        if bs is not None and frame in bs:
            return True
        return f"linkage/{name}/{_frame_key(frame)}" in self.root

    def linkage_frames(self, name: str = "ptv_is") -> list[int]:
        """Sorted frame numbers of one linkage stream (blocks and per-frame)."""
        key = f"linkage/{name}"
        held = set(self._pending_links.get(name, {})) if self._pending_links is not None else set()
        if key not in self.root:
            return sorted(held)
        found = held | {
            _frame_num(k) for k in self.root[key].keys() if k.startswith("frame_")
        }
        bs = self._blocks(key)
        if bs is not None:
            found.update(bs.frames())
        return sorted(found)

    def set_trajid(self, frame: int, name: str, trajid: np.ndarray) -> None:
        """Write the trajid labelling back into a linkage frame group.
        Called only by :func:`openptv2.storage.seal.seal`."""
        self.set_trajid_many(name, {frame: trajid})

    def set_trajid_many(self, name: str, trajids: dict[int, np.ndarray]) -> None:
        """Batched :meth:`set_trajid`: one array write per block, not per frame."""
        missing = list(trajids)
        bs = self._blocks(f"linkage/{name}")
        if bs is not None:
            missing = bs.set_column(
                "trajid",
                {f: np.asarray(t, dtype=np.int32) for f, t in trajids.items()},
            )
        for frame in missing:
            key = f"linkage/{name}/{_frame_key(frame)}"
            if key not in self.root:
                raise RunStoreError(f"No linkage '{name}' stored for frame {frame}")
            self.root[key].create_array(
                "trajid", data=np.asarray(trajids[frame], dtype=np.int32), overwrite=True
            )

    def linkage_names(self) -> list[str]:
        return sorted(self.root["linkage"].keys())

    def clear_linkage(self, name: str = "ptv_is") -> None:
        """Delete every frame's linkage under ``name``, if any exists.

        Call before a fresh forward tracking pass writing to this name: a
        stale entry left by a prior run (different parameters, or the same
        run re-triggered) would otherwise be read back by read_path_frame
        and misread as "this particle is already linked" -- prev/next
        contamination that visibly starves track3d's velocity-gated search
        cascade and silently masks trackcorr's link count with old data
        instead of freshly computed links. No-op if the group is absent.
        """
        key = f"linkage/{name}"
        self._bs.pop(key, None)
        if self._pending_links is not None:
            self._pending_links.pop(name, None)
        if key in self.root:
            del self.root[key]
            self._mark_unsealed()

    def clear_matching(self, frames: Any) -> list[str]:
        """Remove the correspondences (and ray miss) of ``frames``: new detections make them stale.
        Returns the groups something was removed from."""
        cleared = []
        for group in ("correspondences", "rcm"):
            if group not in self.root:
                continue
            keys = [k for k in (_frame_key(f) for f in frames) if k in self.root[group]]
            for key in keys:
                del self.root[group][key]
            if keys:
                cleared.append(group)
        if cleared:
            self._clean = {k: v for k, v in self._clean.items() if k[0] != "c"}
            _retry(lambda: self.root["meta"].attrs.update({"sealed": False, "source_hash": None}))
        return cleared

    def clear_tracking_results(self) -> list[str]:
        """Remove everything tracking derived from the correspondences: every
        linkage, the aligned positions, the ghost probabilities, the holistic
        observations and point sigmas, the trajectory index and caches. A
        sequence run calls this first (docs/plans/2026-12-04-yaml-source-of-
        truth.md, decision 13): links left by an earlier run would point into
        the new correspondences. Returns what was removed (``linkage/<name>``
        or the group name), for the run log."""
        cleared = [f"linkage/{name}" for name in self.linkage_names()]
        for name in self.linkage_names():
            self.clear_linkage(name)
        for group in TRACKING_GROUPS:
            if group == "linkage" or group not in self.root:
                continue
            if len(list(self.root[group].keys())) == 0:
                continue
            del self.root[group]
            self._bs.pop(group, None)
            cleared.append(group)
            if group in self._GROUPS:
                _require_group(self.root, group)
        if cleared:
            meta = self.root["meta"]
            _retry(lambda: meta.attrs.update({"sealed": False, "source_hash": None}))
        return cleared

    def frames(self, source: Optional[str] = None) -> list[int]:
        """Sorted frame numbers present in the store.

        Replaces filesystem globbing for frame discovery (e.g. ``rt_is.*``),
        which silently finds zero frames against a store. Reads
        correspondences by default, falling back to the ``ptv_is`` linkage,
        then to any camera's targets.
        """
        for grp_path in [source] if source else ["correspondences", "linkage/ptv_is"]:
            if grp_path not in self.root:
                continue
            found = {
                _frame_num(k) for k in self.root[grp_path].keys() if k.startswith("frame_")
            }
            if grp_path.startswith("linkage/"):
                found.update(self.linkage_frames(grp_path.split("/", 1)[1]))
            if found:
                return sorted(found)
        cams = self.target_cameras()
        if cams:
            keys = [
                k
                for k in self.root[f"targets/cam_{cams[0]}"].keys()
                if k.startswith("frame_")
            ]
            return sorted(_frame_num(k) for k in keys)
        return []

    # -- trajectory index (written by seal) ------------------------------

    def write_traj_index(
        self,
        trajid: np.ndarray,
        first: np.ndarray,
        last: np.ndarray,
        length: np.ndarray,
        first_row: Optional[np.ndarray] = None,
    ) -> None:
        """Note: unlike the legacy readers (``storage/zarr_store.py``'s
        ``read_zarr_trajectories``, and flowtracks itself), this index labels
        *every* particle with a trajid, including length-1 singletons that
        never linked to another frame. Nothing is silently dropped from the
        store. A caller that wants flowtracks' contract (trajectories of at
        least 2 points) filters on ``length >= 2`` -- see
        ``test_traj_index_matches_legacy_reader_after_singleton_filter`` in
        ``tests/unit/test_run_store.py`` for the exact equivalence.

        ``first_row``: optional row offset into trajectories/pos for each
        trajectory, enabling direct slicing without searchsorted."""
        grp = self.root["traj"]
        grp.create_array(
            "trajid", data=np.asarray(trajid, dtype=np.int32), overwrite=True
        )
        grp.create_array(
            "first", data=np.asarray(first, dtype=np.int32), overwrite=True
        )
        grp.create_array("last", data=np.asarray(last, dtype=np.int32), overwrite=True)
        grp.create_array(
            "length", data=np.asarray(length, dtype=np.int32), overwrite=True
        )
        if first_row is not None:
            grp.create_array(
                "first_row", data=np.asarray(first_row, dtype=np.int64), overwrite=True
            )

    def traj_index(self) -> dict[str, np.ndarray]:
        grp = self.root["traj"]
        if "trajid" not in grp:
            raise RunStoreError("No trajectory index -- run seal() first.")
        return {k: np.asarray(grp[k]) for k in ("trajid", "first", "last", "length")}

    # -- unified particle table -------------------------------------------

    def write_unified_table(self, table: Any) -> None:
        """Write a UnifiedParticleTable to zarr under ``particle_table/``."""
        grp = _require_group(self.root, "particle_table")
        d = table.to_dict()
        for key, val in d.items():
            grp.create_array(key, data=np.asarray(val), overwrite=True)
        grp.attrs.update(
            {"xyz_units": "mm", "time_units": "frame"}
        )

    def read_unified_table(self):
        """Read a UnifiedParticleTable from zarr ``particle_table/`` group."""
        from openptv2.storage.unified_table import UnifiedParticleTable

        grp = self.root["particle_table"]
        d = {k: np.asarray(grp[k]) for k in grp.keys()}
        return UnifiedParticleTable.from_dict(d)

    def has_unified_table(self) -> bool:
        return (
            "particle_table" in self.root
            and len(self.root["particle_table"].keys()) > 0
        )

    # -- trajectories (derived flat cache, written by seal) --------------

    def write_trajectories(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        accel: np.ndarray,
        time: np.ndarray,
        trajid: np.ndarray,
    ) -> None:
        """Flat particle-observation table, one row per (trajectory, frame),
        sorted by ``(trajid, time)``. Positions/velocities in METRES -- this
        is the array set and unit convention flowtracks and openptv-cloud's
        post-processing already use, so downstream tools read it with no
        conversion."""
        grp = self.root["trajectories"]
        grp.create_array("pos", data=np.asarray(pos, dtype=np.float64), overwrite=True)
        grp.create_array("vel", data=np.asarray(vel, dtype=np.float64), overwrite=True)
        grp.create_array(
            "accel", data=np.asarray(accel, dtype=np.float64), overwrite=True
        )
        grp.create_array("time", data=np.asarray(time, dtype=np.int64), overwrite=True)
        grp.create_array(
            "trajid", data=np.asarray(trajid, dtype=np.int64), overwrite=True
        )
        # seal() rescales mm linkage positions ×0.001 to m, and writes ZEROS
        # for vel/accel (openptv2 never differentiates them -- dt is 1 frame
        # throughout; velocities live downstream in m/frame or m/s once a
        # frame rate is known). Zeros carry no physics: mark them unfilled so
        # no reader mistakes them for measured stillness.
        grp.attrs.update(
            {
                "pos_units": "m",
                "length_scale": "mm x 0.001 -> m",
                "vel_units": "unfilled at seal (zeros)",
                "accel_units": "unfilled at seal (zeros)",
                "time_units": "frame",
            }
        )

    def trajectory(self, trajid: int) -> dict[str, np.ndarray]:
        """One trajectory's rows from the sealed ``trajectories/`` cache.

        Raises if the store has never been sealed, or if targets/
        correspondences/linkage have changed since the last seal (checked by
        the caller via :meth:`needs_reseal`, since only ``seal()`` knows how
        to recompute the hash cheaply).
        """
        if not self.sealed:
            raise RunStoreError(
                "trajectories/ is stale or absent -- run "
                "openptv2.storage.seal.seal(store) first."
            )
        grp = self.root["trajectories"]
        tids = np.asarray(grp["trajid"])
        # trajectories/ is written sorted by (trajid, time), so each
        # trajectory occupies one contiguous run -- searchsorted instead of
        # a boolean mask over the whole array.
        lo = int(np.searchsorted(tids, trajid, side="left"))
        hi = int(np.searchsorted(tids, trajid, side="right"))
        if lo == hi:
            raise RunStoreError(f"No trajectory with id {trajid}")
        sl = slice(lo, hi)
        return {
            "pos": np.asarray(grp["pos"][sl]),
            "vel": np.asarray(grp["vel"][sl]),
            "accel": np.asarray(grp["accel"][sl]),
            "time": np.asarray(grp["time"][sl]),
            "trajid": np.asarray(grp["trajid"][sl]),
        }

    def trajectories(self) -> dict[str, np.ndarray]:
        if not self.sealed:
            raise RunStoreError(
                "trajectories/ is stale or absent -- run "
                "openptv2.storage.seal.seal(store) first."
            )
        grp = self.root["trajectories"]
        return {
            k: np.asarray(grp[k]) for k in ("pos", "vel", "accel", "time", "trajid")
        }

    def to_flowtracks_trajectories(
        self,
        first: Optional[int] = None,
        last: Optional[int] = None,
        traj_min_len: int = 2,
    ) -> list:
        """Sealed-store trajectories as flowtracks ``Trajectory`` objects
        (positions in metres, matching flowtracks' own convention).

        Seals the store first if the linkage has changed since the last seal
        (``needs_reseal``) -- callers don't need to remember to call
        :func:`openptv2.storage.seal.seal` themselves. This is the GUI
        display read path (Phase D): it replaces the legacy
        ``read_zarr_trajectories`` walk-the-linkage-at-read-time fallback
        chain with one read of the sealed, source-hash-verified cache.
        """
        from flowtracks.trajectory import Trajectory

        from .seal import needs_reseal, seal

        if self.frames() and needs_reseal(self):
            seal(self)
        if not self.sealed:
            return []

        data = self.trajectories()
        pos, vel, accel = data["pos"], data["vel"], data["accel"]
        time, trajid = data["time"], data["trajid"]

        mask = np.ones(len(time), dtype=bool)
        if first is not None:
            mask &= time >= first
        if last is not None:
            mask &= time <= last
        pos, vel, accel, time, trajid = (
            pos[mask],
            vel[mask],
            accel[mask],
            time[mask],
            trajid[mask],
        )

        trajects = []
        for tid in np.unique(trajid):
            idx = np.where(trajid == tid)[0]
            if len(idx) < traj_min_len:
                continue
            order = np.argsort(time[idx])
            idx = idx[order]
            trajects.append(
                Trajectory(pos[idx], vel[idx], time[idx], int(tid), accel=accel[idx])
            )
        return trajects

    # -- stats ------------------------------------------------------------

    def write_stats(
        self,
        frame: int,
        n_targets: np.ndarray,
        cam_seen: np.ndarray,
        n_quads: int,
        n_trips: int,
        n_pairs: int,
        n_corres: int,
        n_links: int,
        wall_ms: Optional[float] = None,
    ) -> None:
        fg = _require_group(self.root["stats"], _frame_key(frame))
        fg.create_array(
            "n_targets", data=np.asarray(n_targets, dtype=np.int32), overwrite=True
        )
        fg.create_array(
            "cam_seen", data=np.asarray(cam_seen, dtype=np.int32), overwrite=True
        )
        fg.attrs["n_quads"] = int(n_quads)
        fg.attrs["n_trips"] = int(n_trips)
        fg.attrs["n_pairs"] = int(n_pairs)
        fg.attrs["n_corres"] = int(n_corres)
        fg.attrs["n_links"] = int(n_links)
        if wall_ms is not None:
            fg.attrs["wall_ms"] = float(wall_ms)

    def stats(self) -> list[dict]:
        """Per-frame stats records, sorted by frame number."""
        grp = self.root["stats"]
        rows = []
        for key in sorted(grp.keys(), key=_frame_num):
            fg = grp[key]
            rows.append(
                {
                    "frame": _frame_num(key),
                    "n_targets": np.asarray(fg["n_targets"])
                    if "n_targets" in fg
                    else None,
                    "cam_seen": np.asarray(fg["cam_seen"])
                    if "cam_seen" in fg
                    else None,
                    "n_quads": fg.attrs.get("n_quads"),
                    "n_trips": fg.attrs.get("n_trips"),
                    "n_pairs": fg.attrs.get("n_pairs"),
                    "n_corres": fg.attrs.get("n_corres"),
                    "n_links": fg.attrs.get("n_links"),
                    "wall_ms": fg.attrs.get("wall_ms"),
                }
            )
        return rows

    # -- calibrations / mmlut --------------------------------------------

    def has_mmlut(self, cam_idx: int) -> bool:
        """Check if MMLUT table exists for camera index."""
        if "calibrations" not in self.root:
            return False
        cal_grp = self.root["calibrations"]
        cam_key = f"cam_{cam_idx}"
        if cam_key not in cal_grp:
            return False
        cam_grp = cal_grp[cam_key]
        return "mmlut" in cam_grp and "data" in cam_grp["mmlut"]

    def write_mmlut(
        self,
        cam_idx: int,
        nr: int,
        nz: int,
        rw: float,
        origin: np.ndarray,
        data: np.ndarray,
    ) -> None:
        """Cache precomputed MMLUT lookup grid in Zarr store."""
        cal_grp = _require_group(self.root, "calibrations")
        cam_grp = _require_group(cal_grp, f"cam_{cam_idx}")
        lut_grp = _require_group(cam_grp, "mmlut")
        lut_grp.attrs["nr"] = int(nr)
        lut_grp.attrs["nz"] = int(nz)
        lut_grp.attrs["rw"] = float(rw)
        lut_grp.create_array(
            "origin", data=np.asarray(origin, dtype=np.float64), overwrite=True
        )
        lut_grp.create_array(
            "data", data=np.asarray(data, dtype=np.float64), overwrite=True
        )

    def read_mmlut(
        self, cam_idx: int
    ) -> Optional[tuple[int, int, float, np.ndarray, np.ndarray]]:
        """Read cached MMLUT table: (nr, nz, rw, origin, data) or None."""
        if not self.has_mmlut(cam_idx):
            return None
        lut_grp = self.root["calibrations"][f"cam_{cam_idx}"]["mmlut"]
        nr = int(lut_grp.attrs["nr"])
        nz = int(lut_grp.attrs["nz"])
        rw = float(lut_grp.attrs["rw"])
        origin = np.asarray(lut_grp["origin"], dtype=np.float64)
        data = np.asarray(lut_grp["data"], dtype=np.float64)
        return nr, nz, rw, origin, data
