"""Streamlined particle tracking control class."""

from pathlib import Path
from typing import Any, Literal, cast

from openptv2.algorithms.parameters import convert_track_par_to_tuple
from openptv2.algorithms.track import (
    track_forward_start,
    trackback_c,
    trackcorr_c_finish,
    trackcorr_c_loop,
)
from openptv2.algorithms.track3d import track3d_loop
from openptv2.algorithms.track4be import track4be_loop
from openptv2.algorithms.tracking_run import TrackingRun

# Default file naming (matches optv)
default_naming = {
    "corres": "res/rt_is",
    "linkage": "res/ptv_is",
    "prio": "res/added",
}

DEFAULT_MAX_TARGETS = 10000
_MAX_TARGETS_MARGIN = 1.5  # headroom over the largest frame actually seen


def _estimate_max_targets(
    spar: Any, naming: dict[str, str], store: Any, floor: int = DEFAULT_MAX_TARGETS
) -> int:
    """Per-frame target/particle buffers (Frame(num_cams, max_targets), one
    per slot in the 4-frame ring buffer) are preallocated ONCE for the whole
    run and written into with boundscheck disabled in the compiled kernels --
    a frame with more particles than max_targets silently corrupts memory
    rather than raising. The old code hardcoded max_targets=10000 regardless
    of the actual data; this peeks at the real correspondence counts across
    the run's frames via the attached RunStore and sizes from the observed
    maximum instead, so a 20k-particle run doesn't run into the same fixed cap
    a small run happened to fit under.

    The same buffers hold each camera's targets, and Frame.read refuses a
    camera with more targets than max_targets. Cameras usually see more
    targets than there are particles (ghosts, targets seen by one camera), so
    the largest target count is taken too, from the array shapes alone.

    Falls back to `floor` if no counts could be read (e.g. sequence hasn't
    been processed yet).
    """
    counts = []
    if store is not None:
        first, last = spar.get_first(), spar.get_last()
        num_targets = getattr(store, "num_targets", None)
        try:
            cams = store.target_cameras() if num_targets is not None else []
        except Exception:
            cams = []
        for f in range(first, last + 1):
            try:
                pos, _ids = store.read_correspondences(f)
                counts.append(len(pos))
            except Exception:
                pass
            if num_targets is not None:
                counts.extend(num_targets(c, f) for c in cams)

    if not counts:
        return floor
    return max(floor, int(max(counts) * _MAX_TARGETS_MARGIN))


class Tracker:
    """
    Control class for particle tracking.

    Uses functional tracking API (track_forward_start, trackcorr_c_loop, etc.)
    wrapped in a class-based interface matching optv.Tracker.
    """

    def __init__(
        self,
        cpar: Any,
        vpar: Any,
        tpar: Any,
        spar: Any,
        cals: Any,
        naming: dict[str, str] | None = None,
        flatten_tol: float = 0.0001,
        store: Any = None,
        loser_retry: int = 1,
        cold_start_neighbour: int = 1,
        app_weight: float = 0.0,
        use_grid: int = 0,
    ) -> None:
        """
        Initialize Tracker.

        Args:
            cpar: ControlParams instance
            vpar: VolumeParams instance
            tpar: TrackingParams instance
            spar: SequenceParams instance
            cals: List of Calibration instances
            naming: Dict with 'corres', 'linkage', 'prio' file base names
            flatten_tol: Flatness tolerance for epipolar matching
            store: An openptv2.storage.RunStore, or None. When given, every
                frame written/read during tracking also goes through the
                unified store (unconditional dual-write with ASCII).
        """
        self._cpar = cpar
        self._vpar = vpar
        self._tpar = tpar
        self._spar = spar
        self._cals = cals
        self._flatten_tol = flatten_tol
        self._store = store
        # 1 = openptv2 default, 0 = original 3dptv track.c link resolution.
        self._loser_retry = int(loser_retry)
        self._cold_start_neighbour = int(cold_start_neighbour)
        # Appearance cost weight, threaded to TrackingRun (0.0 = track.c).
        self._app_weight = float(app_weight)
        # Uniform-grid candidate search (0 = legacy y-band scan exactly).
        self._use_grid = int(use_grid)

        # File naming
        if naming is None:
            naming = default_naming.copy()
        self._naming = naming

        # Params are the algorithms *Par classes directly; tpar still needs the
        # tuple conversion the tracking loop expects.
        self._cpar_algo = cpar
        self._vpar_algo = vpar
        self._tpar_algo: Any = convert_track_par_to_tuple(tpar)
        self._spar_algo = spar
        self._cals_algo = list(cals)

        # Tracking run object
        self._run: TrackingRun | None = None
        self._current_step: int | None = None
        self._is_initialized = False
        # fast_3d settings; restart() builds a new TrackingRun, so they live here and are copied in
        self.w_epi = 0.0          # soft epipolar penalty weight, 0 = pure 3D
        self.gate_dacc = False    # also refuse links beyond dacc / dangle

        # Optional per-step parameter overrides (openptv2.dynamic_tracking).
        # None (default) => static tracking, unchanged behavior.
        self._dynamic_params: Any = None

    def set_dynamic_params(self, dynamic_params: Any) -> None:
        """Enable per-step tracking-parameter overrides.

        ``dynamic_params`` is a ``DynamicTrackParams`` (see
        ``openptv2.dynamic_tracking``); pass ``None`` to revert to static.
        """
        self._dynamic_params = dynamic_params

    def restart(self) -> None:
        """
        Initialize tracking run (prepare for forward tracking).
        """
        if self._store is not None and self._naming.get("linkage"):
            self._store.clear_linkage(Path(self._naming["linkage"]).name)

        max_targets = _estimate_max_targets(self._spar, self._naming, self._store)

        # Create TrackingRun
        self._run = TrackingRun(
            seq_par=self._spar_algo,
            tpar=self._tpar_algo,
            vpar=self._vpar_algo,
            cpar=self._cpar_algo,
            buf_len=4,  # Standard buffer length
            max_targets=max_targets,
            corres_file_base=self._naming["corres"],
            linkage_file_base=self._naming["linkage"],
            prio_file_base=self._naming["prio"],
            cal=self._cals_algo,
            flatten_tol=self._flatten_tol,
            store=self._store,
            loser_retry=self._loser_retry,
            cold_start_neighbour=self._cold_start_neighbour,
            app_weight=self._app_weight,
            use_grid=self._use_grid,
        )
        self._run._w_epi = float(self.w_epi)  # type: ignore[attr-defined]
        self._run._gate_dacc = bool(self.gate_dacc)  # type: ignore[attr-defined]

        # Initialize forward tracking
        track_forward_start(self._run)

        # Set current step to first frame
        self._current_step = self._spar.get_first()
        self._is_initialized = True

    def step_forward(self) -> bool:
        """
        Process one frame of forward tracking.

        Returns:
            bool: True if more frames remain, False if done
        """
        if not self._is_initialized:
            raise RuntimeError("Tracker not initialized. Call restart() first.")
        assert self._current_step is not None

        # Stop before the last frame: step k links frame k -> k+1, so the last
        # valid step is (last - 1). Mirrors step_forward_3d / range(first, last).
        if self._current_step >= self._spar.get_last():
            return False

        if self._dynamic_params is not None:
            assert self._run is not None
            self._run.tpar = convert_track_par_to_tuple(  # type: ignore[assignment, unused-ignore]
                self._dynamic_params.get(self._current_step)
            )

        # Process current frame
        trackcorr_c_loop(self._run, self._current_step)

        # Advance to next frame
        self._current_step += 1

        return bool(self._current_step < self._spar.get_last())

    def finalize(self) -> None:
        """
        Finalize forward tracking (write the last frame).
        """
        if not self._is_initialized:
            raise RuntimeError("Tracker not initialized. Call restart() first.")

        # Finish at seq_par.last (mirrors full_forward_3d); independent of how
        # many steps ran.
        trackcorr_c_finish(self._run, self._spar.get_last())

    def clone_for_store(self, store: Any) -> "Tracker":
        """A tracker with the same parameters and settings, working on another store (the reversed pass)."""
        other = Tracker(
            self._cpar, self._vpar, self._tpar, self._spar, self._cals, dict(self._naming),
            flatten_tol=self._flatten_tol, store=store, loser_retry=self._loser_retry,
            cold_start_neighbour=self._cold_start_neighbour, app_weight=self._app_weight,
            use_grid=self._use_grid,
        )
        other.w_epi, other.gate_dacc = self.w_epi, self.gate_dacc
        return other

    def _linkage_held(self):
        """Hold this pass's linkage writes in memory and write them once at the end (RunStore.deferred_linkage)."""
        from contextlib import nullcontext

        store = self._store
        return store.deferred_linkage() if store is not None and hasattr(store, "deferred_linkage") else nullcontext()

    def full_forward(self) -> None:
        """
        Run complete forward tracking (restart + loop + finalize).
        """
        with self._linkage_held():
            self.restart()

            # Process all frames
            while self.step_forward():
                pass

            # Finalize
            self.finalize()

    def full_backward(self) -> None:
        """
        Run backward tracking.

        Must be called after full_forward().
        """
        if not self._is_initialized:
            raise RuntimeError("Tracker not initialized. Run full_forward() first.")

        with self._linkage_held():
            trackback_c(self._run)

    def postprocess(
        self,
        cold_start: bool = True,
        reciprocity: bool = True,
        gap_relinking: bool = True,
        max_gap: int = 2,
    ) -> dict[str, Any]:
        """Disk-level trajectory-quality post-passes over the linkage files.

        Run after full_forward (+ full_backward). ``cold_start`` recovers the
        under-linked first transition using the velocity field the later frames
        established; ``reciprocity`` severs any non-bidirectional links; ``gap_relinking``
        bridges occluded particle trajectory gaps. Returns a stats dict.
        """
        from openptv2.tracking_postprocess import (
            count_links,
            enforce_reciprocity,
            relink_trajectory_gaps,
            seed_cold_start,
        )

        base = self._naming["linkage"]
        first, last = self._spar.get_first(), self._spar.get_last()
        store = self._store
        stats: dict[str, Any] = {
            "links_before": count_links(base, first, last, store=store)
        }
        if cold_start:
            stats["cold_start"] = seed_cold_start(
                base, first, last, float(self._tpar_algo.dvxmax), store=store
            )
        if gap_relinking:
            stats["gap_relinking"] = relink_trajectory_gaps(
                base,
                first,
                last,
                max_gap=max_gap,
                max_accel_err=float(self._tpar_algo.dacc),
                store=store,
            )
        if reciprocity:
            stats["reciprocity"] = enforce_reciprocity(base, first, last, store=store)
        stats["links_after"] = count_links(base, first, last, store=store)
        return stats

    def step_forward_3d(self) -> bool:
        """
        Process one frame of 3D tracking.

        Returns:
            bool: True if more frames remain, False if done
        """
        if not self._is_initialized:
            raise RuntimeError("Tracker not initialized. Call restart() first.")
        assert self._current_step is not None

        # Check if we've reached the end (mirrors range(first, last))
        if self._current_step >= self._spar.get_last():
            return False

        if self._dynamic_params is not None:
            assert self._run is not None
            self._run.tpar = convert_track_par_to_tuple(  # type: ignore[assignment, unused-ignore]
                self._dynamic_params.get(self._current_step)
            )

        # Process current frame
        track3d_loop(self._run, self._current_step)

        # Advance to next frame
        self._current_step += 1

        return bool(self._current_step < self._spar.get_last())

    def step_forward_4be(self) -> bool:
        """Process one frame of 4BE tracking. Returns True while frames remain."""
        if not self._is_initialized:
            raise RuntimeError("Tracker not initialized. Call restart() first.")
        assert self._current_step is not None

        if self._current_step >= self._spar.get_last():
            return False

        track4be_loop(self._run, self._current_step)
        self._current_step += 1
        return bool(self._current_step < self._spar.get_last())

    def full_forward_4be(self):
        """Run complete 4BE forward tracking (Ouellette et al. four-frame
        best estimate) -- same stereo-3D input as full_forward_3d, different
        candidate cost. See openptv2.algorithms.track4be."""
        self.restart()
        while self.step_forward_4be():
            pass
        trackcorr_c_finish(self._run, self._spar.get_last())

    def full_forward_3d(self):
        """
        Run complete 3D forward tracking.
        """
        with self._linkage_held():
            self.restart()

            # Process all frames
            while self.step_forward_3d():
                pass

            # Write final frame (mirrors trackcorr_c_finish at seq_par.last)
            trackcorr_c_finish(self._run, self._spar.get_last())

    def full_forward_chunked_parallel(
        self,
        n_workers: int | None = None,
        overlap: int = 4,
        mode: str = "3d",
        postprocess: bool = True,
    ) -> tuple[int, int]:
        """Run complete 3D forward tracking in parallel using temporal chunking.

        Decomposes sequence into overlapping sub-windows, executes single-threaded
        tracking runs concurrently, and stitches trajectories across boundaries.

        Args:
            n_workers: Number of concurrent workers (default: min(cpu_count, 8)).
            overlap: Overlap buffer in frames (default: 4).
            mode: Tracking mode ("3d", "4be", "corr").
            postprocess: Whether to execute trajectory quality postprocessing.

        Returns:
            (total_npart, total_nlinks)
        """
        from openptv2.tracking_chunked import track_sequence_chunked_parallel

        npart, nlinks = track_sequence_chunked_parallel(
            cpar=self._cpar_algo,
            vpar=self._vpar_algo,
            tpar=self._tpar,
            spar=self._spar_algo,
            cals=self._cals_algo,
            store=self._store,
            naming=self._naming,
            flatten_tol=self._flatten_tol,
            n_workers=n_workers,
            overlap=overlap,
            mode=cast(Literal["3d", "4be", "corr"], mode),
            postprocess=postprocess,
        )
        self._is_initialized = True
        return npart, nlinks

    def current_step(self):
        if not self._is_initialized:
            return -1
        return self._current_step

    @property
    def npart(self):
        return self._run.npart if self._run else 0

    @property
    def nlinks(self):
        return self._run.nlinks if self._run else 0


__all__ = ["Tracker", "default_naming"]
