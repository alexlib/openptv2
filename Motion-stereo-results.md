# OpenPTV3 | Where does image motion help?

[Research plan](OpenPTV3-research-plan.md) · Original plan commit `2794abf8` · Base revision `bbe3cf37`

**Decision.** Use short, time-symmetric image paths to rank competing stereo correspondences before triangulation. Retain alternatives for multiview assignment. Keep position refitting experimental. The largest measured gain concerns which partner comes first. Establishing a gain in correct trajectories still requires a full tracking experiment.

![Stereo partner ranks and central position errors](scripts/holistic/motion-stereo.png)

## 1. Can we improve a 3D reconstruction after matching?

For each detection at frame t, search for plausible detections one frame before and after within 8 pixels on test_STB or 50 pixels on the jet. Require the midpoint to fall within 2 pixels. Penalize squared midpoint error plus 0.125 times each squared extrapolation error at t ± 2, capped at 4 for each outer frame. Estimate image velocity from the centered difference. Accept paths with a square-root score at most 1.25 pixels. No identity labels or calibrated OTF enter this estimate.

For a reconstructed position, stack each available camera's projection Jacobian and fit a common 3D velocity to the image velocities. Each Jacobian uses ±0.001 mm perturbations. The fit residual measures compatibility across views. Because the fit uses those same views it is an internal consistency check.

On synthetic test_STB, develop on centers 2–47 and evaluate on 52–97 inclusive, using zero-based frames. The two halves share no images. They can share particle identities. Match seed positions one-to-one to the manifest at 0.03 mm. Of 479,371 evaluated positions, 465,348 matched. Lock thresholds on development frames targeting 99% conditional retention.

| Filter | Matched retained | Unmatched retained |
|---|---:|---:|
| Geometry | 460,610 | 3,681 |
| Geometry, local path quality and motion compatibility | 460,633 | 3,542 |

That is 139 fewer unmatched survivors (3.78%) at nearly equal retention. At 0.10 mm the corresponding counts were 1,183 and 1,119. Unmatched positions can include localization errors and duplicates. Counting every one as a ghost would overstate the evidence. An initially discarded true correspondence cannot be restored by filtering.

## 2. Can we rank partners before matching?

For a true pair, the second image point should remain near the first point's moving epipolar line. Two candidates can be equally close in one frame while only one moves consistently with that line. Evaluate the signed distance rate by perturbing both detections along their velocities by ±0.01 frame. Reversing time changes the sign of the rate and preserves its squared cost.

For each synthetic camera pair, search within 3 pixels of the epipolar segment across z = ±24.61 mm. Rank by squared distance plus 0.25 times squared absolute rate capped at 1.25 pixels/frame before squaring. Fall back to distance alone if either path is unavailable. Choose the weight from 0.0625, 0.25, 1, 4 and 16 by minimizing different-ID survivors at nominal 99% development retention.

Sample 500 source detections for each of six pairs at each center. Development centers were 2, 7, …, 47 and test centers were 52, 57, …, 97. Assign detections one-to-one within 1 pixel of rendered manifest projections for evaluation only. Of 30,000 test anchors, 25,197 had a labelled same-ID partner in the search set. Both paths were usable for 24,852 of these. There were 1,761,418 known different-ID alternatives and 49,629 unknowns. Unknowns compete in ranking. They are excluded from the count of known false pairs.

| Correct partner within | Geometry | Geometry + motion |
|---|---:|---:|
| First choice | 9,819 (38.97%) | 17,882 (70.97%) |
| First two | 15,727 | 21,055 |
| First three | 19,214 | 22,196 |
| First five | 22,053 (87.52%) | 23,220 (92.15%) |
| First ten | 23,772 | 24,228 |
| First twenty | 24,959 | 25,029 |

First-choice performance improved in all ten test centers and all six camera pairs. Motion corrected 8,882 first choices and spoiled 819. Local path quality alone achieved 39.02% and shuffled velocities achieved 28.36%. The result supports cross-camera motion consistency. These correlated observations come from one sequence. The ranking experiment followed the initial 3D test on the same split and needs independent replication.

**Why retain alternatives?** The gain shrinks to 70 cases at rank twenty. At locked development thresholds, known false survivors fell from 487,310 to 455,477, but true survivors also fell from 24,948 to 24,917. Matching retention at 99% directly on the test set gives 486,723 versus 467,066 known false survivors, a 4.04% reduction. This last comparison is descriptive only. Hard pruning can destroy the correct solution.

## 3. Does the signal transfer to real jet images?

Use the calibrated jet detections at one-based centers 53, 58, …, 98. Compare all six pairs within existing four-view correspondences. Use refracted-ray separation in the medium, a 0.12 mm search tolerance and a rate cap of 0.05 mm/frame with weight 0.25.

| First choice agrees with existing four-view partner | Geometry | Geometry + motion |
|---|---:|---:|
| Sequence6, 10,224 comparisons | 8,109 (79.31%) | 9,121 (89.21%) |
| Sequence7, 11,208 comparisons | 8,504 (75.87%) | 9,567 (85.36%) |

Selection favors particles already reconstructed in four cameras. These references share detections and calibration with the tested method. They cannot establish identity accuracy, ghost prevalence or performance on missing particles. Independent rotating camera exclusions remain outstanding.

## 4. Does fitting a trajectory improve position?

On the ten synthetic test centers, use the original 3D point as a linearization origin. Seek observations within 1.5 pixels of the local image prediction at offsets ±1 and ±2. Fit linear and quadratic 3D paths by stacked least squares. Keep the original truth assignments fixed for all 101,243 matched seeds at 0.03 mm.

| Central position error in µm | Median | 90th percentile | 99th percentile |
|---|---:|---:|---:|
| Original | 2.284 | 8.462 | 23.746 |
| Linear fit everywhere | 3.477 | 10.897 | 30.326 |
| Quadratic fit everywhere | 2.802 | 10.944 | 27.003 |
| Selective quadratic fit | 2.026 | 8.397 | 23.676 |

The selective rule uses the quadratic estimate only when the linear fit has full rank, at least three cameras contribute at every frame and the worst used projection residual is below 0.6 pixels. Otherwise it preserves the seed. It updated 45,570 matched points. The median improved by 11.3% while the upper tail barely moved. At 0.10 mm the median changed from 2.298 to 2.041 µm. The rule was chosen after inspecting errors. Freeze it for independent testing. A small residual may favor slowly accelerating particles. Check bias by true acceleration, depth and crowding before use.

Reversing the observations for 500 seeds preserved even coefficients and negated odd coefficients within numerical tolerance. This tests the fit. Whole-track reversal, including conflicts and tie handling, remains open.

## 5. Next decisive test

1. Freeze the weight, support rule and splits. Use an independent synthetic realization with known trajectories. Keep a common candidate graph and compare geometry and motion at equal search budgets of 1, 3, 5, 10 and 20 partners.
2. Resolve competing multiview assignments jointly with one-use constraints on detections. Retain an unmatched option. Audit the 819 regressions by checking where the true partner went and whether a third view restores it.
3. Run the identical linker in both time directions. Measure correct links at matched precision, identity switches, fragmentation, ghost points, velocity and acceleration errors, wall time and peak memory. Test the effect of selective refitting separately.
4. On the jet, rotate all four exclusions, rebuilding seeds from the other views. Compare withheld support against displaced controls by depth and image location on unseen time blocks. Track eligibility and compare the common population separately.
5. Promote a plugin only after independent gains survive these checks. Compare end to end with conventional and holistic OpenPTV2 and OpenLPT under the [benchmark protocol](OpenPTV3-research-plan.md).

## Reproduction on the research Mac

Use the dedicated feature worktree with the existing compiled environment. The scripts read existing detections, camera files, run stores and the synthetic manifest. They do not run image detection from scratch. Required stores are under `~/Documents/Github/openptv_test_STB/res/run_band.zarr` and `../jet_cal/{conventional,sequence7}/res/run.zarr` with their corresponding YAML files. Use a fresh sibling output directory for independent repeats. Figure generation writes the tracked PNG in this worktree.

```bash
cd ~/Documents/ChatGPT/openptv3/motion-stereo
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" MPLBACKEND=Agg VECLIB_MAXIMUM_THREADS=1
out=../motion_trials_repeat
mkdir -p "$out"
for data in stb jet6 jet7
do
  python -m scripts.holistic.motion_stereo "$out" "$data" || exit 1
done
for stage in score pairs pair_score checks window jet_pairs figure
do
  python -m "scripts.holistic.motion_$stage" "$out" || exit 1
done
python -m pytest -q tests/unit/test_motion_stereo.py tests/unit/test_jet*.py tests/unit/test_holistic_*.py tests/unit/test_overlap_*.py
```

The [saved summaries](scripts/holistic/motion_results/) include scores, per-frame and per-pair checks, jet counts and position percentiles. Position matrix rows are the 50th, 90th and 99th percentiles in mm. Columns follow the four methods in section 4. Block 1 uses 0.03 mm and block 0 uses 0.10 mm. Large intermediates are local to `../motion_trials`. The selected unit and regression suite passed 73 tests.

Further tests are in [Multiview-results.md](Multiview-results.md).
