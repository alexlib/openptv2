# OpenLPT Shake-The-Box reference

This benchmark used the C++ CLI at [alexlib/pyOpenLPT revision d45cbccf](https://github.com/alexlib/pyOpenLPT/tree/d45cbccf7430300937df911700beafdc0eddc829). It makes no claim about commercial implementations. It is a local rerun, independent of the upstream Windows summary.

## Reproduce from the feature repository root

Use a clean checkout of the revision below, Git LFS, CMake and a C++20 compiler with OpenMP. The measured build used Apple Clang 21.0.0, CMake 4.4.4, Homebrew libomp and libtiff, Release optimization and six threads. Choose a new output directory. On macOS the default Homebrew prefix is /opt/homebrew.

```sh
git clone https://github.com/alexlib/pyOpenLPT.git pyOpenLPT-ref
git -C pyOpenLPT-ref checkout --detach d45cbccf7430300937df911700beafdc0eddc829
git -C pyOpenLPT-ref lfs pull --include=test/inputs/test_STB/manifest.csv
bash scripts/holistic/stb/run.sh pyOpenLPT-ref stb-output
```

The wrapper builds an isolated copy because the upstream CMake executable target writes under the source directory. The original run redirected only the generated link output path to scratch. The wrapper build was separately verified through configuration, compilation, linking and input preparation. Its run settings differ only in the output directory.

## Run and handoff

- The test_STB case has four 1024 × 1024 cameras and 100 zero-based frames. All 400 local openptv_test_STB TIFFs shared file identities with their source TIFFs. The source manifest is for scoring only.
- Kept the original config.txt except for thread count and output path. The volume is ±20 mm per axis, 0.04 mm per voxel. The configured frequency is 1 Hz. Report derivatives per frame unless a physical clock is justified.
- Kept tracerConfig.txt unchanged. Four initialization frames, two IPR loops, four shake loops, 0.25 shake width, 0.1 ghost threshold, 0.8 px and 1 voxel tolerances, one camera removed in reduced passes, two loops per combination, intensity threshold 30 and radius 2 px. The CLI estimated each camera's optical transfer function.
- The reported STB runtime was 171.18 s. This excludes compilation and scoring. The runtime is the CLI's own counter. Memory was not measured.
- Use the final CSVs in stb-output/out/ConvergeTrack. Namespace TrackID by file and use FrameID and WorldX/Y/Z in source mm. Ignore the initialization snapshots. For comparison in the local OpenPTV coordinate system transform row vectors by (Q @ M).T from openptv_test_STB/world.json. Do this exactly once.
- All four final files had unique (TrackID, FrameID) pairs within each file, complete first five fields, and frame indices within 0–99. The 1,198,549 rows include 190 active short-track rows. See run.json for counts and checksums of the measured run. Parallel reductions and ordering may vary.

## Secondary check

The local openptv_test_STB/score.py --lpt scorer used all 100 frames and excluded the active short-track file. It assigns each point independently to the nearest truth particle within 0.03 mm. This permits many-to-one matches. It found 95.65% of truth particles per frame on average and labelled 0.22% of points as ghosts. Among 14,170 tracks of length at least five, 98.00% had one consistent truth identity throughout. The 1.65 µm RMS position error is conditional on those clean tracks. Its derivative errors use a nine-frame cubic Savitzky–Golay filter in µm/frame and µm/frame². These diagnostics are separate from the primary paired one-to-one comparison over frames 50–99.
