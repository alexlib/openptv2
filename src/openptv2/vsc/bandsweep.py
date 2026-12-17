"""How wide must the epipolar band be, and what does a wide band cost in ghosts? (step 4 of
docs/plans/2026-12-06-vsc-plan-small-changes.md)

For each calibration error of the truth benchmark the blobs are recorded once and matched with a
series of bands (``eps0``, given in pixels here). Scored against the truth: the share of the
particles seen by all cameras that are matched right (recall), the share of the four-camera matches
that are wrong (ghost share), and the number of each.

    uv run python -m openptv2.vsc.bandsweep --experiment <parameters.yaml> --box xmin xmax ymin ymax zmin zmax
"""

from __future__ import annotations

import argparse
import contextlib
import io
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openptv2.vsc import benchmark as bench

DEFAULT_BANDS_PX = (0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_CASES = {"none": (0.0,), "drift": (0.1, 0.25, 0.5, 1.0), "warp": (0.1, 0.25, 0.5)}


@dataclass
class Row:
    kind: str
    disparity_px: float
    band_px: float
    right: int
    ghosts: int
    possible: int

    @property
    def recall(self) -> float:
        return self.right / max(self.possible, 1)

    @property
    def ghost_share(self) -> float:
        return self.ghosts / max(self.right + self.ghosts, 1)


def sweep(setup: bench.Setup, cases: dict | None = None, bands_px: tuple = DEFAULT_BANDS_PX) -> list[Row]:
    """Recall and ghosts of ``cases`` ({kind: sizes in px}; kind "none" is the exact calibration)."""
    pitch = float(setup.rig.cpar.pix_x)
    original = float(setup.vpar.eps0)
    rows: list[Row] = []
    try:
        with tempfile.TemporaryDirectory() as folder:
            for kind, sizes in (cases or DEFAULT_CASES).items():
                for size in sizes:
                    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                        warnings.simplefilter("ignore")
                        if kind == "none":
                            case = bench.Case("none", 0.0, setup.rig, [c for c in setup.rig.cals])
                        else:
                            case = bench.make_case(setup, kind, size)
                        path = Path(folder) / f"{kind}_{size:g}.zarr"
                        positions = bench.record(setup, case.truth, path)
                        for band in bands_px:
                            setup.vpar.eps0 = band * pitch
                            found = bench.match(setup, case.model, path, positions)
                            rows.append(Row(kind, size, band, found["right"], found["ghosts"], found["possible"]))
    finally:
        setup.vpar.eps0 = original
    return rows


def table(rows: list[Row]) -> str:
    out = ["| error | disparity px | band px | right matches | ghosts | recall | ghost share |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r.kind} | {r.disparity_px:g} | {r.band_px:g} | {r.right} | {r.ghosts} | "
                   f"{100 * r.recall:.1f} % | {100 * r.ghost_share:.2f} % |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--experiment", required=True, help="parameter file whose calibration to imitate")
    parser.add_argument("--box", type=float, nargs=6, required=True, help="xmin xmax ymin ymax zmin zmax [mm]")
    parser.add_argument("--particles", type=int, default=1500)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--bands", type=float, nargs="+", default=list(DEFAULT_BANDS_PX))
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        setup = bench.experiment_setup(args.experiment, np.array(args.box), particles=args.particles,
                                       frames=args.frames, noise_px=args.noise)
    text = table(sweep(setup, bands_px=tuple(args.bands)))
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
