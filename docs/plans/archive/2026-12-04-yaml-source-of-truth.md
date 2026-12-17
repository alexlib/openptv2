# The YAML file is the run: output store, run log, overrides, toolkit-free core

Status: decided 2026-12-04 (design interview, three rounds); implemented
2026-12-05 (steps 1-10, local commits, to land as one PR with #73). Builds on [the plugin plan](../2026-12-04-plugin-design-from-trackntrace.md).

## Principles

- **The YAML parameter file is the only source of truth for a run.** An
  experiment can have many YAML files, for runs that differ by one value or
  not at all. The GUI and batch read the same file and give the same results.
- **Plugins** decide what the GUI offers; they let YAML parameters exist
  without a GUI widget and still run.
- **Switching to another GUI system must stay easy**: plugins and the headless
  core load no GUI toolkit; the GUI is a thin layer over the run engine, the
  YAML and the run store.
- **Robust**: a run either matches a YAML file and is logged, or doesn't run.

## Decisions

### Output store (Q1-Q4, Q10, Q13, Q14)

1. The YAML names its output store: a new top-level section `output:` with
   `store: res/run.zarr`.
2. The path is relative to the YAML file's folder, must end in `.zarr`; an
   absolute path is allowed.
3. A YAML without the key behaves as today; whenever the GUI or batch saves a
   YAML, the key is written explicitly.
4. Two YAMLs naming the same store share it: a run writes over a store whose
   previous run came from a different YAML (different hash in its run record),
   with a warning naming that YAML, and logs it. To keep results apart, give
   the YAML another store name.
5. Batch `--output` is an override of `output.store` (decision 6); the copy it
   makes after the run today goes.
6. A tracking-only run whose store has no correspondences for the run's frames
   stops: "store X has no correspondences for frames A-B; run the sequence step
   with this YAML first". An `input.store` key is considered later if needed.
7. Tools given a folder instead of a YAML use one resolver: one YAML, or YAMLs
   that all name the same store, give that store; YAMLs naming different
   stores stop with a list of them. Tools also accept a YAML.

### Batch overrides and the run log (Q5-Q7, Q11, Q12, Q15, Q16, Q21)

6. Batch may override YAML values from the command line; it **writes the
   overridden values into the YAML file before the run** (once, from the parent
   process, never from parallel workers), so the file describes the results it
   last produced.
7. Overrides that change results write their YAML key: `--tracker` /
   `--tracking-plugin` (`track.tracker`, `plugins.selected_tracking`),
   `--direction`, `--holistic-rounds`, `--shared-correction`,
   `--sequence-plugin` (`plugins.selected_sequence`), `--output`
   (`output.store`), the frame range (`sequence.first`, `sequence.last`).
   `--track3d` means `--tracker fast_3d` (with a message). Execution flags
   (`--mode`, `--workdir`, number of processes) are logged, not written;
   `--engine`, `--debug-mode` stay ignored.
8. Every run, from the GUI or batch, is logged in an append-only
   `<experiment folder>/run_log.jsonl`, outside the store so that it survives
   the store being overwritten. Two lines per run with one run id: "started"
   before anything runs, "finished" or "failed" (with the error) after.
9. An entry holds: time, command line, YAML path and its SHA-256 before and
   after, each overridden key with old and new value, the full previous YAML
   text **only when the run changed the file**, the output store, frames,
   steps, plugins and versions, outcome; and the SHA-256 of the calibration
   files, masks and background images the YAML names (images: name pattern
   and count only).
10. The per-store run record (plugin plan, step 3) stays and carries the same
    input hashes.

### GUI (Q17, Q18)

11. Before every run the GUI saves the active YAML, so memory and file agree,
    and logs the hash of the file used.
12. Before saving, the GUI compares the file's hash with the one it loaded; if
    the file changed on disk (e.g. batch wrote overrides) it offers to reload or
    overwrite instead of silently reverting.

### Consistency of results (Q19, Q20, Q8)

13. A stage run removes the later stages' outputs it makes stale, and logs it:
    a sequence run clears all linkage, the aligned positions and the trajectory
    cache; every tracker clears its own linkage before writing. (Checked: a
    sequence rerun used to leave the old linkage, whose rows then refer to the
    new correspondences.)
14. Identical YAMLs give identical stores (apart from run records and
    timestamps), twice in a row and serial vs parallel. A difference is a bug.
    Test on test_cavity_small, sequence and the three kept trackers.
15. The epipolar candidate limit is a YAML key, `criteria.candidate_limit: 200`
    (`null`: no limit), applied by every run; `set_candidate_limit` stays for
    direct library use.

### Toolkit-free core and plugins (Q9, Q22-Q25)

16. Order of work: merge `feat/pipeline-extract` (ADR-002 stage 1, part 1) into
    `main` as it is, after the full suite, the pure-Python fallback and mypy
    pass on the merge; its remaining steps are separate PRs. Then the plugin
    branch, then this work.
17. Toolkit-free covers the whole headless core: `import openptv2`,
    `openptv2.pipeline`, `openptv2.config`, `openptv2.storage`,
    `openptv2.plugins`, every built-in plugin and the batch command load no GUI
    toolkit, not even the `traits` core. Only `openptv2.gui` may. Guarded by a
    test in a fresh process.
18. The loader constructs plugins positionally, `Tracking(pipeline_module, exp)`,
    so plugins written with ADR-002's `pipeline=` or the old `ptv=` both work;
    the docs say `pipeline`.
19. As ADR-002: no new context type; GUI and batch give plugins an `exp` built
    from the same saved YAML.

## Assumptions (stated, not asked)

- A YAML without `output.store` resolves as today (`res/run.zarr`, or a
  dataset's own `run.zarr` beside the YAML when that is what exists); the
  resolved path is what gets written on save.
- Batch writes the YAML with the GUI's writer (`yaml.safe_dump`, key order
  kept): comments are not kept, as with the GUI's save today. The parameter
  YAMLs in `test_data` have none.
- A YAML batch can't write (read-only) stops the run with a clear message.
- Log lines are JSON with a schema version and a random run id.

## Implementation order (each a commit, tested)

1. Merge `feat/pipeline-extract`; merge the plugin branch. **Done** (#71, #72).
2. Toolkit-free guard test and fixes (17); positional plugin construction (18).
   **Done** in PR #73 (CI green); plugins are built by the name their
   constructor gives the engine (`pipeline=`, `ptv=`, else positional), since
   two built-in trackers take other settings first.
3. `output.store` and the one resolver (1-3, 7). **Done** on
   `feat/output-store` (stacked on #73).
4. Run log, GUI and batch, input hashes (8-10). **Done** on `feat/run-log`
   (stacked on step 3): `openptv2.pipeline.run_log`. The plugin loader logs
   every stage it runs, so a script's run is logged too (`source: library`);
   batch and the GUI's entry points open the run first (`batch`, `gui`) and
   the stages join it; parallel workers join the parent's run and write
   nothing. Besides the files the YAML names, the ROI polygons
   (`mask_<cam>.txt`, read by every run) are hashed. Input files are found
   from the parameters the run uses; until step 9 the GUI's may differ from
   the file, whose hash is what the log shows.
5. Batch overrides written to the YAML (5-7). **Done** on `feat/run-log`:
   `openptv2.config.overrides.write_overrides`. Unlike the stated assumption,
   it edits the raw YAML (only the overridden keys change, plus
   `output.store` when missing) instead of re-saving through the GUI's
   writer, which would also rewrite unrelated keys; a tracker choice goes
   through `apply_tracking_setup`, as the Tracking dialog writes it. Written
   atomically (temporary file, then rename). `--output` with a bare name means
   `res/<name>`, as the old copy did. `--track3d` used to set an attribute
   nothing read (it had no effect); it now means `--tracker fast_3d`.
   `openptv track` now passes the tracker flags too. The batch tests' session
   datasets are writable copies, so no test rewrites a committed YAML.
   **Consequence:** `--mode tracking --output new.zarr` (documented for
   benchmarks and the VFC tutorial) now tracks in an empty store; the docs
   now say `--mode both`. Running several YAMLs' trackers on one store's
   correspondences needs the `input.store` key that decision 6 left for
   later.
6. Warning when overwriting another YAML's store (4); tracking-only check (6).
   **Done** on `feat/run-log`. The run log's opening (`logged_run`) compares
   the store's last run record with the run's YAML and warns
   (`StoreOverwriteWarning`), logging `store_written_by`. Unlike decision 4's
   wording, a YAML is identified by its path seen from the store (recorded as
   `yaml_from_store`), not its hash: the same YAML's hash changes with every
   edit, and two YAMLs with the same content are still two runs; moving the
   experiment folder changes nothing. A tracking run stops
   (`MissingCorrespondencesError`) when its store lacks the correspondences of
   any frame of the run; a tracker class may declare `reads = ()` to opt out.
   **`input.store` added** (decision 6 left it for later; step 5 made it
   needed): a tracking run of a YAML with `input.store` copies that store's
   sequence results (no tracking groups) into its own store first, afresh
   each run (holistic tracking rewrites correspondences, so reusing an old
   copy would differ), swapping the copy in so a failure leaves the store as
   it was; the input store is only read; the copied run records are marked
   `from_input_store`. Such a YAML's own sequence step is refused. Also fixed:
   two_phase and `align_4cam` looked for the store from the working folder,
   not the YAML.
7. Stale outputs cleared (13). **Done** on `feat/run-log`:
   `RunStore.clear_tracking_results()` (every linkage, aligned positions,
   ghost probabilities, holistic observations and sigmas, trajectory index
   and caches) runs before every sequence run, once per run (a parallel
   run's parent clears before its workers start); before a tracking run the
   loader clears the linkage the tracker declares it writes (`ptv_is`, or
   `linkage:<name>`), other trackers' linkage stays. What was cleared is
   printed and logged (`clear_stale` in the run's stages). Found: two_phase
   wrote only its run's frames, so a shorter rerun kept the old links of the
   later frames. Not covered: a tracking-only rerun on a store whose
   correspondences holistic tracking (`holistic_rounds` > 0, off by default)
   already corrected starts from the corrected ones; `input.store` gives
   every run the same starting correspondences.
8. `criteria.candidate_limit` (15). **Done** on `feat/run-log`: a
   `CriteriaParams` field (default 200, `null`: no limit, at least 2),
   applied where every run reads its criteria (`_populate_vpar`: batch,
   parallel workers, the GUI's sequence and single-frame correspondences),
   so a limit a script or an earlier run set never carries over into a run.
   `set_candidate_limit` stays for direct library use.
9. GUI: save before run, changed-on-disk check (11, 12). **Done** on
   `feat/run-log`, toolkit-free: `ParameterManager` keeps the hash of the
   YAML as loaded or last saved (`loaded_sha256`, `changed_on_disk()`);
   saving what the file already says leaves it untouched.
   `Experiment.save_active()` asks `Experiment.on_yaml_changed(path)`
   (`overwrite` / `reload` / `cancel`) when the file changed on disk, and
   without it raises `YamlChangedOnDiskError`; it returns whether it saved.
   The GUI wrappers (`pipeline.ptv.run_sequence_plugin` /
   `run_tracking_plugin`) save first and don't start a run that wasn't saved
   (after a reload the user runs again with the reloaded values). The GUI
   only supplies the dialog (`_ask_yaml_changed`, pyface Yes/No/Cancel). The
   check applies to every GUI save, so a YAML another tool wrote (the
   calibration GUI, `openptv warmup`) is no longer silently reverted either.
10. Determinism test (14). **Done** on `feat/run-log`:
    `tests/unit/test_yaml_determinism.py` runs test_cavity_small (frames
    10000-10003, sequence and each of two_phase, trackcorr, fast_3d) twice
    in a row into one store, and serial against parallel (2 processes), and
    compares what the stores hold per frame (targets, correspondences,
    ray-convergence miss, linkage, ghost probabilities) and the trajectory
    cache. All identical; no bug found. Compared through the store's API, not
    file by file: linkage block files carry a generation number that a rerun
    increments.
11. One method picker per stage, options generated from the plugin's
    declaration (plugin plan step 1b). **Done** on `feat/run-log`:
    [2026-12-05-method-pickers-and-generated-forms.md](2026-12-05-method-pickers-and-generated-forms.md).
    The GUI's run buttons read the selected methods from the YAML with the
    batch's own `resolve_selected_plugins`, so GUI and batch run the same
    names; every run checks the plugin's YAML section against its `Params`.
