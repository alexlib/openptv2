# Split "sequence" into detection and correspondence; then preview caching and marimo forms

Status: split implemented 2026-12-05 (user: accept changed results for the other methods; refuse
old custom `Sequence` plugins; translate `selected_sequence`). The split itself is decided (user): detection and correspondence are
different things and must be interchangeable, for example bubble detection with a correspondence
that uses a completely different calibration model. Order: split, then plugin plan step 4
(preview with stage caching), then step 1c (marimo forms).

## Today

A sequence plugin does both. The standard one runs `py_sequence_loop` (detect, match,
triangulate, shared-blob pass, ROI, light check). The four others (bubbles, contour mask, rembg,
rembg + contour) each carry their own copy of the matching, without the shared-blob pass, the
triangulation choice, the ray-miss values, the light check or the trajectory ROI. So choosing
bubble detection silently switches those off.

## Design

Three stages, with the run store as the only thing passed between them:

| Stage | Reads | Writes | Plugin contract |
|---|---|---|---|
| detection | images | targets per camera and frame | class `Detection`, `do_detection()` |
| correspondence | targets | correspondences, 3D points, ray miss | class `Correspondence`, `do_correspondence()` |
| tracking | the above | linkage | class `Tracking` (unchanged) |

- A correspondence plugin gets targets in pixels from the store and chooses its own camera model.
  Nothing in the contract requires `.ori` calibrations, so a different calibration model is a
  different correspondence plugin with its own `Params`.
- Built in. Detection: `default` (threshold and size limits), `bubble`, `contour`, `rembg`,
  `rembg_contour`, and `existing` (keep the targets in the store; replaces
  `pft_version.Existing_Target`). Correspondence: `default` (epipolar matching, `ptv.triangulation`,
  `ptv.shared_pass`, `ptv.light_check`, trajectory ROI), moved out of `py_sequence_loop`.
- YAML: `plugins.selected_detection`, `plugins.selected_correspondence`. An old
  `selected_sequence` is read as the pair it meant and rewritten on the next save; it is not kept
  beside the new keys (one source).
- Clearing stale results: detection clears correspondences and linkage, correspondence clears
  linkage.
- Batch: `--mode detect | match | sequence (both) | tracking | both (all)`.
- GUI: two pickers where "Sequence → Method" is now, each with its own options.
- Run log and determinism records get one entry per stage.

## Steps (each a commit, tested)

1. Move the standard matching into one function reading targets from the store. Proof: the same
   store contents as today's `py_sequence_loop` on test_cavity_small and test_splitter, serial and
   parallel, with and without shared pass and light check.
2. The `Detection` and `Correspondence` contracts in the loader; built-ins; YAML keys and the
   mapping of old names; stale-result clearing; run log.
3. The four other methods become detection plugins; their copies of the matching are deleted.
4. GUI pickers, batch modes, docs.

## Open decisions

1. **Results of the four other methods change** after step 3: they get the standard matching, with
   your triangulation, shared pass, light check and ROI settings. Recommended: accept this; their
   own copies were incomplete.
2. **Old custom plugins with a `Sequence` class** (in an experiment's `plugins/` folder).
   Recommended: keep running them as a combined stage with a warning that says how to split;
   the alternative is to refuse them.
3. **Old YAMLs with `selected_sequence`.** Recommended: translate and rewrite on save, as above.

## After the split

**Step 4, preview with stage caching. Done 2026-12-05** (`openptv2.batch.preview`, `openptv preview`,
the Preview button of Tracking parameters). On a few frames, keep each stage's results in a scratch
store, keyed by the hash of the YAML keys that stage reads (from the declarations). Changing a
tracking option reruns tracking only; a matching option reruns matching and tracking. Three stages
make this finer than before. Check: timed on test_cavity_small.

**Step 1c, marimo forms. Done 2026-12-05** (`gui/params_marimo.py`, `gui/parameters_nb.py`; the
save rules moved to the toolkit-free `openptv2.choices`). A renderer of `FieldSpec` into marimo widgets beside
`gui/params_form.py`; no new declarations. Check: one notebook that shows each method's options,
writes the YAML with the same rules as the dialogs.
