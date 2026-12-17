# Parallel stereo matching inside one frame: what to learn from ShakeTheBox (plan)

Status: **plan, 2026-12-11. Not implemented, not approved.** Moved unchanged from the STB-lite draft (its §5 and
Phase 5), because it is about matching speed, not about STB-lite; see [STB-lite](2026-12-11-stb-lite-plan.md) (Step 4, frame-parallel repair) for
the repair pass's own parallelism. Measured on branch `shake_openptv2` since the draft: threads gave no gain for the
shake; less work per particle (separable spots, 2.2x) did. The gate below (identical match sets, >= 1.5x at 20k
targets) stands.

## 1. What ShakeTheBox actually does (`-fopenmp`, Eclipse `.cproject`)

Stereo-matching (`Calibration.cpp::Stereomatch`) has exactly two OpenMP
loops, and they encode the transferable pattern:

1. **Candidate generation** (line 329): `#pragma omp parallel
   shared(cleanlist) { #pragma omp for }` over cam-0 targets. Each
   iteration is independent (read-only occupancy grids, thread-private
   candidate lists); only the final `push_back` of each accepted quad is
   `#pragma omp critical(cleanlist)`.
2. **Triangulation** (line 501): parallel `for` over candidate matches,
   each `WorldPosition()` independent; appends under one unnamed
   `#pragma omp critical`.

Then the conflict rules run **sequentially**: preference counting
(`GroupAndPickMin` per camera) and greedy best-match selection
(`fill_in`). The same shape repeats elsewhere: shaking = parallel `for`
over particles with a per-particle copy of the OTF table and indexed,
conflict-free writes (`IPR.cpp:442`, `STB.cpp:1059` — the latter
hardcoding `num_threads(24)`); short-track linking and pruning use the
*mark-and-sweep* variant (parallel threads set `erase_vector` /
`candidate_used`, one sequential sweep erases — `STB.cpp:353`), because
deleting inside the loop would invalidate the iteration.

**The pattern to learn is the split, not the pragma:**
*parallel map (generate + score + triangulate, indexed writes) →
sequential resolve (greedy assignment under conflicts).*

Anti-patterns in that code **not** to copy:

- `critical` appends make `cleanlist`/`matchedPos` order
  thread-dependent (nondeterministic ties downstream) and serialise on
  every accepted match. Indexed slots / two-pass CSR are strictly better.
- Unsynchronised `avgsize++`/`numlists++` races (line 373).
- For >4 cameras, `push_back` in one critical block and a later
  `pop_back` in another can remove a *different thread's* entry.
- `candidate_used` bool writes race: two short tracks can claim the same
  candidate in the same sweep.
- Hardcoded `num_threads(24)` ignores the machine and nested parallelism.

## 2. What OpenPTV2 already does (measured, `2026-11-29-parallel-sequence.md`)

| level | mechanism | notes |
|---|---|---|
| frames (detection, matching) | `ProcessPoolExecutor` (spawn), `OPENPTV_NUM_WORKERS`, `ptv.parallel_preprocess` (default off) | 120-frame symptom: 15.1 s serial → 2.4 s @16 procs; processes scale under the GIL |
| camera pairs, per frame | shared `ThreadPoolExecutor` (`thread_pool.get_executor`, one pool per process, PID-aware) submitting `_build_adjacency_for_pair` per pair | ≤6 tasks at 4 cams; the compiled inner loop runs `nogil`-adjacent segments, so threads help even on GIL builds for the typed sections |
| cameras, per frame | `ThreadPoolExecutor(max_workers=num_cams)` in `correct_frame` | 4 tasks, Python-object bound |
| tracking kernels | `@cython.nogil` kernels callable from threads; free-threaded wheels (`cp314t`) make CPU-bound Python threads real | `docs/developer_guide/free_threading.md` |
| OpenMP/`prange` | **removed on purpose** (`archive/2026-08-24-remove-prange-openmp-plan.md`): `num_threads` was never wired above 1 in production, forced-on showed no benefit at ~750 particles/frame, and it cost `libomp`/`libgomp` packaging on every platform | the `num_threads=1` parameter still sits dead in `track_kernels_corr`/`track.py:1207`; `free_threading.md`'s claim that trackcorr uses OpenMP `prange` is stale |

## 3. Recommendation for OpenPTV2 stereo-matching

**Do not reintroduce OpenMP `prange` by default.** The archived decision
was evidence-based at production densities; STB's loops pay off because
they run over 10⁴–10⁵ particles/frame *inside one frame*. OpenPTV2's
frame-level process pool already saturates cores for batch runs. Intra-
frame parallelism is worth adding only where it helps (a) single-frame /
few-frame latency, (b) scaling past the 6-pair task ceiling, and (c) the
STB-lite repair pass — and then in this order:

- **P1 (no build changes, do first).** Make the per-pair candidate scan
  (`algorithms/correspondences.py:_build_adjacency_for_pair`, currently a
  sequential typed loop appending to doubling buffers) a **two-pass CSR**
  `nogil` kernel: pass 1 counts candidates per cam-1 target (the
  best-`candidate_limit`-by-`corr/dist` logic is per-target local, so it
  is parallel-safe), prefix-sum, pass 2 fills preallocated slots at
  `off[i]+rank`. Submit target-range **chunks** to the existing shared
  thread pool (or `prange` later) — deterministic, no critical sections,
  no realloc. Load-balance with guided/dynamic chunks: candidate counts
  vary spatially, static index blocks imbalance. Apply the same
  indexed-slot treatment to `point_position_batch`
  (`algorithms/orientation.py`): it is a `ccall` holding the GIL with
  *shared* scratch arrays (`vertices`, `directs`, `midpoint`) — give each
  chunk/thread private scratch (or per-point slots), keep outputs
  indexed by point. Triangulation was measured at ~100 ms / 2·10⁵ points
  (PR #`method=` description), so this is a latency win, not a batch win.
- **P2.** Parallelise clique *enumeration* only (`four_camera_matching`
  etc.: per-cam-0-target quad/triplet generation into per-chunk buffers,
  sized by the existing `_bound_quads/_bound_triplets`), leaving
  `take_best_candidates`/`tusage` greedy resolution sequential — the STB
  split exactly. Only if profiling (`bench/limits/dense_matching.py`
  stage timings at 4k/20k/40k targets) shows enumeration dominating.
- **P3 (only on evidence).** Cython `prange(schedule='guided',
  nogil=True)` wrapping the P1/P2 kernels. Costs, from the archived plan:
  `-fopenmp` (Linux), `-Xpreprocessor -fopenmp` + Homebrew `libomp`
  (macOS wheels/delocate), `/openmp` (Windows) in `setup.py`; a
  pure-Python fallback shim so `scripts/run_fallback_tests.py` still runs
  `algorithms/*.py` interpreted; and a hard thread budget so
  frames(processes) × pairs(threads) × prange(threads) cannot oversubscribe
  (one knob, e.g. `ptv.match_threads`, defaulting to
  `ceil(cores / frame_workers)`). Gate: ≥1.5× single-frame speedup at
  20k targets with *identical* match sets, or do not merge.

For STB-lite itself ([STB-lite plan](2026-12-11-stb-lite-plan.md), Step 4): the repair worker is per-frame independent once
predictions are computed, so reuse the proven frame-chunk `ProcessPool`
pattern (`match_correspondences_batch_parallel`: spawn, chunk frames,
each worker reads its own store view, writes only its frames; linkage
merges sequentially in the parent). Tier-B `scipy.least_squares` fits are
GIL-bound Python — parallelise over frames (processes), not threads,
unless a `nogil` fitter replaces them. The parent computes all predictions
once (read-only broadcast), workers never race on the store.

For other (non-Cython) codes the STB loops transfer almost verbatim:
C/C++ OpenMP `parallel for` over reference-camera targets with
thread-private lists + indexed/two-pass output + sequential greedy
resolve; Rust `rayon::par_iter`; Go worker pools. The transferable asset
is the map-then-resolve decomposition and the mark-and-sweep deletion
pattern, not OpenMP syntax.

## Risk

- **`prange` creep**: P3 reopens a settled packaging decision
  (`docs/plans/archive/2026-08-24-remove-prange-openmp-plan.md`); it needs the dense benchmark to justify itself.

## Phases (separate PR)

P1 two-pass CSR adjacency + private-scratch triangulation; P2 clique
enumeration if profiled; P3 `prange` only on meeting its gate. Clean up
the dead `num_threads` parameters and the stale OpenMP claims in
`free_threading.md` either way. Benchmarks in `bench/limits/`:
identical match sets at 4k/20k/40k targets, single-frame latency and
40-frame batch scaling, thread-count sweep 1…cores.
