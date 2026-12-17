# Ray residuals and hybrid self-calibration (opt-in)

!!! abstract "In short — the proposition of this page"
    OpenPTV2 keeps its **default calibration scoring unchanged**. This page documents an
    **opt-in alternative**: score a photo dot by a light line traced back into the water
    ("ray" mode), optionally followed by a short polish in the old photo-dot scoring
    ("hybrid"). Use it only for refractive (glass + water) recalibration of an already
    assembled rig with a decent starting calibration, and keep the new cameras only if a
    held-out check improves. The ray method reaches the same optimum as the default; it is
    not more accurate by itself. Its value is exactness without a stale bending table, a
    fairer plate check through glass, and a possible path to future in-water workflows.

Related pages: [Self-Calibration (API and scripts)](self-calibration.md) ·
[Reprojection RMS vs Ray Convergence](calibration-rms-vs-rcm.md) ·
[Ray Tracing vs Radial Shift](ray-tracing-vs-radial-shift.md) ·
[Synthetic Truth Rig](synthetic-rig.md)

## The two ways to score one photo dot

A calibration fit repeatedly asks: *"How far is my current guess from the measurements?"*
For one particle and one camera there are two equivalent ways to answer.

```text
        OLD WAY (default): guess -> photo
        ================================

  3D point P ------------------------------+
     |                                     |  calculate where P should
     |  bend through glass/water           |  appear in the photo
     v                                     v
  [glass]                            predicted dot o
                                          x  <- real dot in photo
                                          |
                                     error = distance(o, real dot)  [pixels]


        NEW WAY ("ray"): photo -> guess
        ================================

  real dot o ------------------------------+
     |                                     |  trace the light line back
     |  bend backwards through glass/water |  through glass into water
     v                                     v
  [glass]                            straight line L in the water

  3D point P - - - - x - - - - - - - - - -  L
                     ^
             error = sideways distance from P to L   [mm, shown as pixels]
```

If the distance is zero, both methods agree exactly: the point lies on the line **iff** it
projects onto the real dot. Near the solution the two error numbers are also almost the same
size. So the ray method is an alternative calculator, not a different physical model and not
a source of extra accuracy.

What is different is the work and the failure modes:

| | Default (reprojection) | Ray |
|---|---|---|
| Start | 3D point | real photo dot |
| Calculation | forward bending solve (iterative) | direct step-by-step bending back (no iteration) |
| Needs a precomputed bending table (MmLut)? | No, but may use one for speed | No |
| Danger during a fit | a table baked for the starting settings silently goes stale as settings move | none from tables; lines are rebuilt every step |
| Error units | pixels in the photo | sideways mm in the water, converted to pixels |

In both cases the fit drops any MmLut carried by the input cameras, because a fit changes
exactly the settings the table was baked for. Tracking and matching keep using the MmLut —
it is the right tool there, where settings are fixed and millions of projections are needed.

## The three modes

`joint_self_calibrate(..., residual_mode=...)` accepts:

| Mode | What happens | Reported RMS | When |
|---|---|---|---|
| `"reprojection"` (**default**) | photo-dot comparison for the whole fit | photo pixels | normal choice everywhere |
| `"ray"` | ray-line distance for the whole fit | pixel-equivalent ray distance | experiments, very large refractive fits |
| `"ray_then_reprojection"` (**hybrid**) | ray fit first, then a short photo-dot polish (max 10 evaluations) | photo pixels | refractive recalibration when you want the table-free main fit **and** a final judgement in pixels |

The hybrid runs the two scorings **in sequence, never together**. Simultaneous residuals
would count every dot twice against the priors, the known-body anchor and the dumbbell
length — the balance would change without any new information. Priors stay anchored at the
original starting cameras across both stages.

```text
  HYBRID SEQUENCE
  ===============

  starting cameras + particle positions
                |
                v
  +-------------------------------+
  | STAGE 1: ray scoring          |   wide-to-narrow steps,
  | "how far from each line?"     |   lines rebuilt every step,
  +-------------------------------+   no bending table needed
                |  ray optimum
                v
  +-------------------------------+
  | STAGE 2: photo-dot polish     |   at most 10 evaluations,
  | "how far in the photo?"       |   finishes in plain pixels
  +-------------------------------+
                |
                v
  new cameras (+ RMS before/after in pixels)
                |
                v
  held-out check (even frames / LOCO / known length)
                |
        improved? ---- no ----> keep the old cameras
                |
               yes
                v
        accept the new cameras
```

## When to try it, and when not

### Try the hybrid when **all** of these hold

- The rig was assembled first and is calibrated **in place**, looking through glass/water.
- A **decent starting calibration** exists (previous calibration of the same setup, or the
  regular plate/dumbbell calibration done just before). Focus/angle adjustments after that
  are fine; a completely new rig is not.
- The fit will **move settings** that a bending table was baked for (cameras, lens terms,
  glass distance/thickness/indices).
- You have **clean tracer points** (or plate views, see below) in quantity.
- You can **verify on data the fit did not use**: held-out frames, leave-one-camera-out
  error, a known wand/body length, or matching yield. This verification is part of the
  method, not an optional extra.

### Do not use it when

- **Cold start.** No starting calibration yet: do the regular plate/target or dumbbell
  calibration first.
- **In air / no bending.** The ray scoring degenerates to straight lines; use the default.
- **The seed calibration belongs to another setup** (different tank, glass, focus or lens).
  A wrong seed model gives wrong lines. Note the hard limit measured on a synthetic wedge
  rig: strong glass tilt that the flat-layer model cannot represent mismatches by several
  pixels under *both* scorings.
- **Only one camera sees the plate** (plate seeds, below) — there is no multi-camera
  triangulation to seed from.
- **No scale anchor and absolute size matters.** Tracers fix consistency, not scale;
  hybrid or not, you still need a known body, plate geometry or dumbbell length.
- **The existing fit already converges well and quickly.** The hybrid then just adds a
  polish stage. On a small synthetic refractive fit it cost 0.34 s / 45 evaluations versus
  0.23 s / 35 for pure reprojection, reaching the same cameras within ~0.02 mm.

### Plate seeds and gates (`prepare_bundle`)

For plate photography through glass/water, `prepare_bundle(..., seed_cals=..., cpar=...)`
uses the same idea before the plate bundle starts:

```text
  PLATE SEED FLOW
  ===============

  labelled dots in >= 2 cameras
                |
                v
  trace every dot's line back into the water
                |
                v
  triangulate dots where lines nearly meet
                |
                v
  lay the known flat plate shape over the dots
  (move/rotate only, no stretching; grossly wrong
   dots are trimmed and the fit repeated)
                |
                v
  score each view: exact photo-dot error < gate?
                |
        +-------+--------+
        |                |
     passes           fails (mislabelled?)
```

Views without a multi-camera triangulation are seeded by the old straight-line guess,
converted into the seed world and refitted on ray distances, then scored the same way.
The tilt gate and the cross-camera agreement gate are unchanged, and with no seed
calibrations (or all-air multimedia) the old path runs exactly as before.

Measured on synthetic cavity plate views: the old gate rejected a correctly labelled
view at 1.10 px (limit 1.00 px) and seeded plate poses 0.56–1.90° / 0.86–2.61 mm off;
the ray seeds kept 16/16 views and landed within 0.01° / 0.01 mm. Swapped labels are
still rejected.

!!! warning "Scope limit — read this before expecting miracles"
    The plate **bundle itself** (`bundle_plate_poses`) remains the existing straight-line
    (pinhole) bundle. Ray seeds improve its start and its view gates; they do not make the
    bundle refractive. A true in-water plate bundle on ray residuals is future work, not
    part of this opt-in step.

## How to turn it on

Nothing changes by default. There are three doors, from easiest to deepest:

### 1. Convenience wrapper (real runs, with held-out acceptance)

```python
from openptv2.calibration_consistency import self_calibrate_from_store

res = self_calibrate_from_store(
    store, frames, cals, cpar, vpar,
    body=body,                       # optional scale anchor
    residual_mode="ray_then_reprojection",   # opt-in; default stays "reprojection"
)
res.accepted        # True only if the held-out jump fell and matching yield held
res.rms_before_px, res.rms_after_px
```

The wrapper's default remains `"reprojection"`. It was tried as hybrid and reverted: on
the camera-set-changes recipe the held-out jump was marginally better (0.09 vs 0.11 px)
but the fit RMS worse (0.77 vs 0.73 px) — mixed evidence, so promotion waits.

### 2. CLI / script (experiments on a finished run)

```bash
# module CLI: fit + held-out acceptance, writes a NEW cal folder only if accepted
uv run python -m openptv2.calibration_consistency selfcal <run folder> \
    --residual-mode ray_then_reprojection

# experiment script: compare variants, held-out LOCO printed per variant
uv run python scripts/selfcal_real.py <run folder> \
    --residual-mode ray_then_reprojection --variants all --nfev 200
```

Both default to `"reprojection"`; the flag is the explicit opt-in.

### 3. API (your own fitting code)

```python
from openptv2.selfcal import joint_self_calibrate

res = joint_self_calibrate(obs_px, x0, cals, cpar, vpar=vpar,
                           residual_mode="ray_then_reprojection")
```

### GUI design (proposal, deliberately conservative)

The current GUI "Tracer self-calibration" button runs a different, exterior-only fit
(`autocalibration.tracer_self_calibrate`); it is **not** changed by this option. When the
joint fit gets a GUI entry, the toggle should be placed there, off by default:

```text
  Joint self-calibration dialog (proposed)
  ----------------------------------------
  [ ] Use ray residuals first (refractive recalibration)
      ^ default OFF
      |
      +-- enabled only when: multimedia is refractive (not all-air)
                             AND starting calibrations are loaded
      +-- always followed by: held-out check before anything is written
      +-- choice + RMS before/after printed to the log
```

The GUI must never enable this silently for a cold start or an in-air rig: those are
exactly the cases where it adds nothing.

## Which in-repo data exercises this

| Case | What it tests here |
|---|---|
| `test_data/test_cavity_small` (+ `ground_truth/`) | Primary refractive case. The synthetic truth rig used in tests is built from its parameters (`synthetic_rig.cavity_rig`); unit tests perturb its cameras and check recovery in all three modes. |
| `test_data/test_cavity` | Larger cavity run; parameters supply the volume used by the synthetic rig. Suitable for a `selfcal_real.py` smoke run on a copy. |
| `test_data/calibration` (calblock) | In-air target case: the ray plate path must fall back to the old behaviour unchanged (covered by in-air synthetic plate tests). |
| `test_data/dumbbell` | Orientation files only, no observations — load smoke only, no fitting case. |
| *(none in repo)* | No labelled plate views (`plate.yaml` rigs live outside the repo), so plate seeds are tested on synthetic cavity plate views, not real plate photos. |

## Evidence so far (and its limits)

- Synthetic cavity rig, perturbed cameras: reprojection, ray and hybrid all recover the
  same optimum (centres agree ~0.02 mm, RMS < 0.05 px). Per-point cost of building rays
  measured ≈163 ns vs ≈197 ns for forward projection — a modest gain that solver overhead
  largely hides on small fits.
- Real camera-set-changes recipe: mixed (see above) — hence opt-in, not default.
- Extreme wedge-glass truth vs flat-layer seed model: several-pixel mismatch under both
  scorings. The method cannot repair a seed model that does not represent the rig.

## FAQ

**Is ray mode more accurate?**
No. Zero ray distance and zero photo-dot error are the same condition. Differences appear
only through the optimisation path, stopping rules and robust-loss weighting.

**Does it fix scale?**
No. Tracers constrain consistency only. Keep the known-body/dumbbell anchor.

**Does it replace the MmLut?**
No. Fits drop the table because their settings move; tracking/matching keep it because
their settings are fixed and speed matters most there.

**What would make this the default one day?**
Held-out improvement on real rigs (jump/LOCO down, known-length error down, matching
yield not down) across more than one dataset — plus, ideally, the future refractive
plate bundle. Until then: opt-in only.
