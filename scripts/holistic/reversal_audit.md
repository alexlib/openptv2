# Time order and ghost candidates on the calibrated jet

Run from the overlap worktree on the Mac with the local test_STB manifest and run_band store. Use a fresh folder.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" MPLBACKEND=Agg
out=$(mktemp -d)
python -m scripts.holistic.jet_reverse_runs "$out" ../jet_cal/conventional
python -m scripts.holistic.reversal_audit "$out" jet
python -m scripts.holistic.jet_disputes "$out"
python -m scripts.holistic.jet_pairs "$out"
python -m scripts.holistic.jet_offset "$out"
python -m scripts.holistic.jet_offset "$out" "$PWD/../jet_cal/sequence7"
python -m scripts.holistic.reversal_audit "$out" stb
python -m scripts.holistic.reversal_truth "$out"
```

Sequence6, frames 1–100. Both runs used two_phase with direction both and no holistic refinement. Matched nodes by frame and 3D position within 0.00001 mm. Compare adjacent links in consecutive segments of at least five positions. The 563 differences split into 173 also found before length filtering in the opposite run, 350 absent with endpoints available, and 40 with competing partners. Segment IDs refer to the order-specific run. Images at missing camera projections passed a local brightness check on 1049/1099 eligible endpoint-view occurrences (repeated endpoints possible), versus 132/2198 shifted controls. Brightness is insufficient to assign identity. Of 25 distinct competing point pairs, 23 use disjoint camera sets 03 and 12. The latter is higher in world Y in all 23. Median separation 0.163 mm. Frame 8 shows one example. The single-position fit to all four centroids there has RMS 1.72 px.

For the offset test use observations with four assigned camera detections and incoming and outgoing links. Compare Y from views 12 minus Y from 03 to the centered Y displacement over adjacent frames. The association is descriptive. Depth, speed, optics and exposure timing may be confounded. No timing correction applied.

Synthetic test_STB uses a fixed cloud from run_band.zarr. Retrack frames 50–99 in isolation in the four modes. Assign predictions to truth once per frame by one-to-one maximum-cardinality minimum-distance matching, before evaluating the links. A link with either endpoint unmatched is classified separately from a link between different matched IDs. Count distinct particle observations once per group. Unmatched means unresolved at that tolerance and includes localization errors and duplicates. Agreement means intersection of the filtered outputs with time mapped back. No second length filter is applied after intersection.

At 0.10 mm, 27,121 of the 27,185 links added by bidirectional tracking over forward only connect the same true ID. Of the remainder, 43 have unmatched endpoints and 21 switch IDs. Of 39 competing disputed links, 21 connect the same ID, 2 have unmatched endpoints and 16 switch IDs. In the 417,822 common links 105 have unmatched endpoints and 174 switch IDs. At 0.03 mm, 4,685 of 5,156 disputed links connect the same ID, compared with 5,108 at 0.10 mm. Use this as a diagnostic of the linker on these reconstructions. Do not transfer rates to the experimental jet.
