# Can intermediate images distinguish two continuations?

The short-gap benchmark and the controlled pairing experiment answer different questions. Keep the original prediction command as the default. The new models are experimental.

## Blind ranking of real gaps in synthetic tracks

Frames 1–100 supplied 71,794 isolated candidate patches across four cameras. Each camera uses median peak-normalized 7 × 7 patches in 5 × 5 subpixel phase bins and interpolates between them. Selection favours bright unsaturated tracers. Repeated appearances are included. The remaining frames have already been explored in earlier studies.

All methods use the frozen motion gate and weight 5. The peak control takes the maximum in a 3 × 3 region. The matched filter fits a nonnegative amplitude to the predicted tracer. The conditional fit tests how much additional signal it explains after fitting the nearest existing track within 3.5 pixels. Overlapping templates share pixels in a single two-column nonnegative least-squares fit. Saturated pixels are excluded from fits, with fallback to centre contrast if too little template remains. No individual tracer identity is supplied.

| Method | Events at 2,943 joins | Switches | Events at 3,312 joins | Switches |
|---|---:|---:|---:|---:|
| OpenPTV2 | 6571 | 11 | 6615 | 75 |
| Motion | 6576 | 4 | 6621 | 50 |
| Centre pixel | 6585 | 2 | 6621 | 46 |
| Local peak | 6586 | 2 | 6621 | 50 |
| Template | 6587 | 2 | 6621 | 49 |
| Conditional template | 6582 | 2 | 6621 | 51 |

At 0.50 mm the template gains two events over the centre pixel at the small budget. It adds no events and three switches at the large budget. This is insufficient to replace the current scorer. In frames 101–200, the strongest sampled contrast had only unrelated projections within 1.5 px for 8/26 switches versus 4/970 same-ID joins at the larger budget. Nearby projections do not prove which tracer generated the light.

## Controlled two-particle test

Use mutual nearest labels at 0.35 mm to supply two starting observations within 1.5 mm and their two later observations, randomized in order. Require incoming and outgoing track fragments and a shared measurable image sample. Compare both permutations without providing their identity to the scoring function. Motion uses 3D endpoint velocities as in the short-gap scoring, without the search gate or acceptance budget. Previous and subsequent links come from the stored tracker. This is an oracle-selected assignment task. It bypasses candidate generation, false detections and missing endpoints. The two tracers need not themselves overlap. The merge flag means either shares a component with any tracer.

The short test has 3,696 choices at 3, 6 or 9 frame intervals. Motion alone made zero errors. For the longer exploratory stress test, sample five intermediate times at sixths of each interval. Compare a straight path with a cubic Hermite curve matching the 2D endpoint positions and velocities. Estimate each slope by a median of up to five secants outside the gap. Fall back to a line when slopes are missing. The image-only pairing score averages either centre support or jointly explained signal over common views and times. For each assignment the joint fit accounts for both predicted particles on the same union of pixel supports with clipped pixels masked. Combined scores subtract five times image support from the average 3D motion cost.

| Wrong pairings | 18 intervals | 36 intervals | 60 intervals | Total |
|---|---:|---:|---:|---:|
| Trials | 884 | 823 | 751 | 2458 |
| 3D motion | 1 | 9 | 31 | 41 |
| Motion + straight path, centre | 0 | 6 | 72 | 78 |
| Motion + straight path, joint fit | 0 | 6 | 62 | 68 |
| 2D minimum acceleration, endpoints only | 0 | 1 | 5 | 6 |
| Motion + curved path, centre | 0 | 0 | 2 | 2 |
| Motion + curved path, joint fit | 0 | 0 | 3 | 3 |

The endpoint-only control minimizes integrated squared acceleration of the cubic across cameras with complete slopes, falling back to 3D motion if none qualify. It is a separate decision rule, so differences from this control cannot be wholly attributed to image data. The curved models were proposed after seeing the straight-path failure. On 1,936 shifted starts in the same sequence the corresponding counts were 24 for 3D motion, 4 for minimum acceleration and 1 for each curved image variant. Repeated particles and overlapping windows mean the shifted starts are a sensitivity check. Independent validation is still needed.

![Camera 4 predictions on the same data](Pair-112-172.png)

The example was selected after scoring. At frames 112 and 172 the endpoint IDs are 535 and 524. Both motion controls prefer the wrong pairing. At frame 142 in camera 4 the correct prediction samples two saturated pixels, while the alternative samples intensities 2 and 3. The joint fit excludes saturation. The centre test counts it as support.

## Reproduction

Use the environment and root variable from README.md. Each command runs from the feature worktree root. Results are recorded in patch-results.jsonl, paired.jsonl, crowding.jsonl and pair-results.json. Arrays in pair-results follow the order 3D motion, motion plus centre, motion plus joint, centre alone, joint alone, then the endpoint-only control when curved. Ties are separate.

```sh
python -m scripts.overlap_recovery.patch_benchmark "$root" > patch-results.jsonl
python -m scripts.overlap_recovery.audit "$root" > paired.jsonl
python -m scripts.overlap_recovery.crowding "$root" > crowding.jsonl
python -m scripts.overlap_recovery.swap "$root" > swap.jsonl
python -m scripts.overlap_recovery.swap "$root" --stress > stress.jsonl
python -m scripts.overlap_recovery.swap "$root" --stress --curved > control.jsonl
python -m scripts.overlap_recovery.swap "$root" --stress --curved --alternate > alternate.jsonl
python -m scripts.overlap_recovery.summarize swap.jsonl stress.jsonl control.jsonl alternate.jsonl
```
