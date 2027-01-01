# Stage 14 · Does directional uncertainty improve tracking?

**Decision, 1 January 2027.** Keep the existing motion gate. The geometry variant gained links on development data, but a modest spherical expansion produced similar results. Both increased identity switches outside those six windows.

[Aggregate CSVs](scripts/holistic/geometry_results/) · [Stage 12 protocol](Link-recovery.md) · [Masked motion](Masked-motion.md)

## Methods

Run four synchronous extension rounds. Keep candidates within the original radius L (20 µm synthetic, 65 µm jet). For additional candidates within 2L, compute the projection Jacobian J at the measured ray intersection for contributing cameras. The covariance variant accepts displacement d from the prediction if

$$d^T [ L^2 I + (0.35\,\mathrm{px})^2 (J^TJ)^{-1}]^{-1}d < 1.$$

Use a regularized solve. The 0.35 px tolerance is a heuristic inherited from Stage 13. This approximates isotropic motion uncertainty plus directional measurement uncertainty. It does not estimate uncertainty of prior positions. The guard variant instead penalizes weak directions by adding the projected inverse information penalty to squared distance and testing against (1.5L)². Two temporal controls project the next outward point using constant velocity. They require a single detection within 1 px in two or three cameras, unique among the relaxed proposals in that direction and frame. Confirmation can use occupied peaks and does not claim them.

## Development results

Same 900,000 adjacent truth links, minimum five positions and 30 µm one-to-one scoring tolerance. The spherical controls were selected after seeing the initial geometry result.

| Gate | Correct | Switches | Unmatched |
|---|---:|---:|---:|
| Original 20 µm | 818,205 | 111 | 1,523 |
| Covariance | 819,142 | 111 | 1,546 |
| Guard | 818,808 | 113 | 1,529 |
| Next two views | 819,607 | 117 | 1,572 |
| Next three views | 819,224 | 115 | 1,543 |
| Spherical 24 µm | 818,942 | 111 | 1,532 |
| Spherical 26 µm | 819,166 | 111 | 1,543 |
| Spherical 28 µm | 819,360 | 113 | 1,554 |

Covariance gained 967 and lost 30 correct links relative to the original four rounds. The 26 µm control gained 996 and lost 35. The control and outside tables use this four-round reference. The full trials use Stage 10 before extension as reference. Added-edge reversal and target ownership passed for covariance and three-view confirmation in all nine synthetic blocks.

## Additional synthetic check

Reprocessed 84 TIFFs in frames 52–58, 72–76 and 91–99. The 225,000 eligible links come from disjoint frames of the same sequence. Particle identities can recur. The short windows emphasize boundaries and the five-position threshold. They do not establish transfer to independent flows.

| Gate | Correct | Switches | Unmatched | Newly scored switches on new edges | On existing short chains |
|---|---:|---:|---:|---:|---:|
| Original | 202,993 | 38 | 360 | — | — |
| Covariance | 203,264 | 42 | 362 | 3 | 1 |
| Spherical 26 µm | 203,264 | 43 | 363 | 4 | 1 |

The switch audit matches edges by frame and original point index or new target tuple. No original scored switch disappeared. No additional switch came from rematching an existing edge. Both extensions exposed a pre-existing switched edge at the length threshold in the five-frame block. The other errors require addressing new associations.

## Physics and real jets

| Gate | Masked top-decile recovery | Natural round-four gain | Top-decile gain | p99 second-difference error (µm) | Jet held-out hits / added points | Shifted hits |
|---|---:|---:|---:|---:|---:|---:|
| Original | 92.90% | 0.924 | 0.931 | 20.59 | 54,955 / 77,658 | 264 |
| Covariance | 95.29% | 0.943 | 0.907 | 25.65 | 56,932 / 80,979 | 272 |
| Spherical 1.3L | 97.13% | 0.925 | 0.913 | 25.49 | 58,367 / 83,416 | 280 |

Masked recovery uses 11,753 high-acceleration cases in the complete-chain replay. Natural round-four populations differ, with only 132, 138 and 137 high-acceleration triples respectively. The p99 error is for all identity-correct round-four triples. Four-camera jet link totals were 316,450, 317,210 and 317,791. Rotating holdouts across the four jet windows shows more supported positions but slightly lower support fractions. These counts cannot validate identity. Timing columns cover only the extension in concurrent exploratory runs.

**Next experiment.** Test whether two independent track ends agree on identity through a disputed interval. Compare retaining the original chains, joining, swapping and abstaining with identical camera measurements. Audit new edges and promoted chains separately. Require no increase in switches and report high-acceleration recovery and extreme errors on separate data.

## Reproduction

Use the Stage 12 environment, sibling data and compiled loc_all/peaks.so detector. Start with a new output folder because geometry_check protects existing stores.

```sh
mkdir ../geo14
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.geometry_trial ../geo14 covariance guard
python -m scripts.holistic.geometry_trial ../geo14 next2 next3
python -m scripts.holistic.geometry_trial ../geo14 iso65
python -m scripts.holistic.directional_control ../geo14
python -m scripts.holistic.masked_motion ../geo14 geometry
for mode in covariance next3 iso65; do python -m scripts.holistic.extension_noise ../geo14 "$mode"; done
python -m scripts.holistic.geometry_check ../geo14
python -m scripts.holistic.switch_origin ../geo14
```
