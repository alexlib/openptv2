# Recipes: what to do in your situation

Each recipe starts from what you have and what you want, and sends you to the [course](../course/index.md) for the basic
steps instead of repeating them. Recipes are named for the situation, not for the lab where the data came from.

| You have ... | You want ... | Recipe |
|---|---|---|
| two rigs of four cameras each and a hand-held dots plate | a calibration for each rig (OpenCV-style free-pose plate calibration), then tracking | [Two rigs of four cameras, hand-held plate](plate-calibration-two-rigs.md) |
| one rig and a target with known 3D points | the classic calibration | [One rig, a target with known 3D points](calibration-known-target.md) |
| cameras on both sides of a water cell | to track through two windows | [Cameras on both sides of a water cell](water-cell-two-sides.md) |
| a calibration you are not sure about | to know whether it is good enough | [Course page 8: is the calibration good?](../course/08-calibration.md) |
| tracks that break when the camera set changes | to find out if the cameras are the cause, and repair it | [Tracks break when the set of cameras changes](camera-set-changes.md) |
| walls, wires or reflections detected as particles | only the particles detected | [Median background](background.md) |
| dense seeding, merged blobs | more tracks | [Dense seeding](dense-seeding.md) |
| noisy velocities or jumps in the tracks | fewer wrong links, at 2 to 3 times the tracking time | [Spatial consensus](accuracy-spatial-consensus.md) |
| many runs sharing one calibration, or a server | to process in batch | [Many runs and servers](many-runs-and-servers.md) |
| a dumbbell | to calibrate or check scale | [Dumbbell](dumbbell.md) |
| a rig calibrated in MyPTV (`camN_cal_points`, Tsai or extended-Zolof `camN` files) | OpenPTV2 camera files for the same rig | [OpenPTV2 for MyPTV users](openptv2-for-myptv-users.md) |
| a rig calibrated in proPTV (`markers_c{N}.txt`, Soloff `soloff_c{N}{x,y}.txt`) | OpenPTV2 camera files for the same rig | [OpenPTV2 for proPTV users](openptv2-for-proptv-users.md) |
| a rig calibrated in pyOpenLPT (`cam{N}.txt`: PINHOLE, POLYNOMIAL or PINPLATE) | OpenPTV2 camera files for the same rig | [OpenPTV2 for pyOpenLPT users](openptv2-for-pyopenlpt-users.md) |
| a rig calibrated with pycalib (YAML/JSON `K/d/R/t`) | OpenPTV2 camera files, then anchored self-calibration + tracking | [OpenPTV2 for pycalib users](openptv2-for-pycalib-users.md) |
