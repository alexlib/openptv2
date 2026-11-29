# Glossary

Developer vocabulary for openptv2. Terms are in the order a contributor meets them.
For the user-facing glossary (frames, pixels, targets, …) see
[`docs/course/glossary.md`](docs/course/glossary.md).

| Term | Meaning |
|---|---|
| **experiment** | A configured run: a YAML parameter file plus the resolved camera calibrations and parameter objects (`cpar`, `vpar`, `spar`, `tpar`, `track_par`). Held by `Experiment` (see `openptv2.config`). |
| **pipeline** | The headless execution path: detection → correspondence → triangulation → tracking → store. Lives in `openptv2.pipeline`. Does not import `gui`. |
| **config** | Parameter loading and the experiment container (`openptv2.config`). Owns the YAML↔object conversion. |
| **run** | One execution of the pipeline over a frame range, writing to a `RunStore`. `pipeline.run(exp)` is the public entry point. |
| **RunStore** | The on-disk Zarr store (`run.zarr`) holding targets, matches and trajectories. See `openptv2.storage`. |
| **tracker** | A tracking algorithm selected by name (`two_phase`, `trackcorr`, `fast_3d`, …). Resolved by `tracking_setup.resolve_tracking_setup`. |
| **sequence** | The detection + correspondence + triangulation pass over a frame range (no temporal linking). A `Sequence` plugin performs it. |
| **plugin** | An optional, named module providing a `Sequence` and/or `Tracking` class. Loaded by `openptv2.plugins.loader`. |
| **tracking** | Temporal linking of matched points into trajectories. A `Tracking` plugin performs it. |
| **module** | A Python file with a single, well-defined responsibility and a small interface. (Design vocabulary.) |
| **interface** | The set of names a module exposes; the surface tests cross. |
| **seam** | A place where two modules meet; the boundary a test can substitute. |
| **adapter** | A module that translates one interface into another (e.g. `openptv2.api.*` adapting `algorithms.*`). |
| **depth** | How much complexity a module hides behind its interface. Deep = small interface, large implementation. |
| **shallow** | An interface nearly as complex as the implementation; usually a candidate for deepening. |
| **leverage** | How many callers benefit from one interface. |
| **locality** | How close a change is to where its effects are felt. |
| **exp** | Shorthand for the experiment object passed to plugins and the pipeline (`self.exp`). |

### Deferred concepts (not yet introduced)

- **TrackingContext** — a single object bundling `pipeline` + `exp` for plugins. Considered in ADR-002 and deferred: no concrete need yet; the `pipeline` module plus `exp` already form the interface.
- **config dataclass** — a single schema replacing `TrackPar`/`TrackingParams`/… Deferred to Candidate 2.
