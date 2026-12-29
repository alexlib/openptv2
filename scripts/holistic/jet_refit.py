"""Fit a refractive model to early tracers and plate, then score frozen correspondences."""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from openptv2.calibration import Calibration
from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.selfcal import numbered_dots, triangulate_pixels
from scripts.holistic.jet_spatial import pair


def project(x, cs, cp):
    return np.stack([project_pixels(x, c, cp) for c in cs], axis=1)


def loco(xy, cs, cp, vp):
    e = []
    for i, c in enumerate(cs):
        y = xy.copy()
        y[:, i] = np.nan
        e.append(project_pixels(triangulate_pixels(y, cs, cp, vp), c, cp) - xy[:, i])
    return np.linalg.norm(np.stack(e, 1), axis=2)


def main(root):
    run = root.parent / "jet_cal/conventional"
    cp, vp, cs, _ = load_parameters(run / "parameters_Run1.yaml")
    _, xyz, obs, _ = numbered_dots(run, cs, cp)
    reserved = np.arange(len(xyz)) % 4 == 1
    a, b = [np.load(root / f"data{i}.npz") for i in (6, 7)]
    train = (a["t"] <= 45) & (a["id"] >= 0)
    test = (a["t"] >= 56) & ~np.isin(a["id"], a["id"][train]) & (a["id"] >= 0)
    rng = np.random.default_rng(480)
    # Equal chance per track before sampling a second point.
    ids = a["id"][train]
    ix = rng.choice(
        len(ids),
        800,
        replace=False,
        p=(1 / np.bincount(ids)[ids]) / len(np.unique(ids)),
    )
    xy = a["xy"][train][ix]

    def score(cams):
        plate = np.linalg.norm(project(xyz, cams, cp) - obs, axis=2)[reserved]
        print("plate", np.sqrt(np.nanmean(plate**2)))
        for s, q in [(6, a["xy"][test]), (7, b["xy"])]:
            e = loco(q, cams, cp, vp)
            d = pair(q, (cp, vp, cams))
            print(
                s,
                len(q),
                "px",
                np.percentile(e, [50, 90, 99]).round(4),
                "med cameras",
                np.median(e, 0).round(3),
                "dy um",
                np.percentile(abs(d[:, 1]) * 1000, [50, 90]).round(2),
            )

    score(cs)
    base = np.array(
        [
            np.r_[
                c.get_pos(),
                c.get_angles(),
                c.get_primary_point(),
                c.get_radial_distortion()[:2],
                c.get_decentering(),
                c.get_affine(),
            ]
            for c in cs
        ]
    )
    glass = cs[0].get_glass_vec().copy()
    scale = np.array(
        [1] * 3
        + [0.003] * 3
        + [0.1, 0.1, 0.5, 0.00005, 0.0000005, 0.0001, 0.0001, 0.001, 0.001]
    )
    for name, n, w in [("pose", 6, 2), ("lens", 15, 2), ("lens4", 15, 4)]:

        def err(p):
            mat = base.copy()
            mat[:, :n] += p[3:].reshape(4, n) * scale[:n]
            for c, row in zip(cs, mat):
                c.set_pos(row[:3])
                c.set_angles(row[3:6])
                c.set_primary_point(row[6:9])
                c.set_radial_distortion(np.r_[row[9:11], 0.0])
                c.set_decentering(row[11:13])
                c.set_affine_trans(row[13:])
                c.set_glass_vec(glass + p[:3] * [0.5, 0.5, 3.0])
            q = triangulate_pixels(xy, cs, cp, vp)
            target = (project(xyz, cs, cp) - obs)[~reserved]
            return np.r_[
                (project(q, cs, cp) - xy).ravel(),
                target[np.isfinite(target)] * w,
                p * 0.5,
            ]

        result = least_squares(err, np.zeros(3 + 4 * n), max_nfev=28, ftol=1e-6)
        err(result.x)
        print(name, result.success, result.nfev, np.max(abs(result.x)))
        dest = root / name
        dest.mkdir(exist_ok=True)
        paths = [
            (str(dest / f"cam{i}.tif.ori"), str(dest / f"cam{i}.tif.addpar"))
            for i in range(4)
        ]
        for c, paths_i in zip(cs, paths):
            c.write(*paths_i)
        score([Calibration.from_file(*f) for f in paths])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
