# Stage 32 | Predicting camera positions without a future partner

**Decision.** Keep the local median image offset. For one-sided prediction use a constant velocity least-squares fit over the last seven 3D observations, or all available if only five or six exist. Estimate a separate median offset in each camera with at least three exclusive matches from the last five observations within 1.5 px, otherwise use zero. The position forecast never uses future detections or updates between horizons. This research module does not change production behavior or calibration.

## Validation design

Use archived compact detections from recordings 8–10, ignoring stored trajectories. Stage 31 used five 31-frame blocks per recording. Take four further blocks halfway between those centers, then four more shifted by 45 frames. The three sets are disjoint within each recording. Different windows need not contain independent particles.

On the middle set, select pairs across five hidden frames by Stage 31 reciprocal prediction. Require exclusive peaks within 0.5 px in three cameras throughout. Uncorrected passes 119 of 1,134, the sequence 6 field passes 116, and track-local correction passes 622. An eight-pixel shift passes zero. This comparison selects track pairs with support on both sides.

For the harder one-sided evaluation take **every** trajectory reaching the end of a 13-frame flank, independently in both directions. No matching partner is required. Test histories of 2, 3, 5, 7, 9 and 13 positions and partial or full quadratic extrapolation. On the middle set, seven-position linear prediction improved five-step tight matches from 628 to 745 compared with five-position linear prediction. Half quadratic over up to 13 observations was competitive but the shorter linear model needs less history.

## Final check on the shifted windows

The seven-position model was selected before scoring this set. Count 3,053 endpoints across both directions. Each horizon is scored separately against the same track population. Require at least three exclusive peak matches within the given radius. The shifted control passed zero at every horizon.

| Steps | Raw 0.5 px | Local 0.5 px | Raw 1.5 px | Local 1.5 px |
|---|---:|---:|---:|---:|
| 1 | 716 | 1,890 | 2,812 | 2,855 |
| 2 | 567 | 1,483 | 2,692 | 2,756 |
| 3 | 435 | 1,132 | 2,505 | 2,592 |
| 4 | 336 | 912 | 2,360 | 2,451 |
| 5 | 264 | 720 | 2,128 | 2,228 |

At one step the gain at 0.5 px held in all six recording/direction groups. Even with correction the tight radius misses 1,163 endpoints. Use it for priority searches and keep wider fallback available. This measures image agreement, not correct identities, ghost rate or an end-to-end speedup.

## Secondary tests

On the original Stage 31 windows, robust linear drift of the local offset produced mixed gains. Keep the median. On the middle blocks rotate a held-out camera through all four roles. Using only the other cameras' gap residuals within 0.75 px, solve for a single 3D displacement over the gap with a ridge penalty of 4,000 in squared px/mm. The held-out camera still contributes to the observed flanks. Perturbing its gap residuals cannot change its own prediction.

Over 22,680 camera/frame predictions the pooled fit raised matches within 0.5 px from 17,785 to 17,982. Distance capped at 1.5 px, with misses charged the cap, improved in all 12 blocks. Total wide matches fell from 20,657 to 20,653. This remains an optional diagnostic.

## Reproduction

Use the Stage 31 sibling directories and activated environment. Regenerate development caches with the updated collectors for the drift test. Use a fresh folder for confirmation.

```sh
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
mkdir ../trend32 ../forecast32
python -m scripts.holistic.field_trial ../trend32 collect
python -m scripts.holistic.target_transfer ../trend32 collect
python -m scripts.holistic.offset_trial ../trend32
cp ../trend32/train6.npz ../forecast32/
python -m scripts.holistic.target_transfer ../forecast32 collect confirm
python -m scripts.holistic.rotating_refine ../forecast32
python -m scripts.holistic.jet_forecast ../forecast32
python -m scripts.holistic.jet_forecast ../forecast32 fresh
```

The [confirmation](scripts/holistic/forecast_results/transfer.csv), [rotating camera](scripts/holistic/forecast_results/rotate.csv) and [final forecast](scripts/holistic/forecast_results/fresh.csv) CSVs repeated byte for byte. [Drift comparison](scripts/holistic/forecast_results/trend.csv).
