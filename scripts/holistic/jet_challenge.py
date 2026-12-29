"""Do spatial or motion terms generalize to the original conflicts?"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from openptv2.calibration import Calibration
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore
from openptv2.storage.linkage_blocks import BlockSet
from scripts.holistic.jet_refit import project
from scripts.holistic.jet_residual import features, fit
from scripts.holistic.jet_spatial import pair


def main(root):
    case = root.parent / "jet_audit"
    p = case / "False"
    cp, vp, cs, _ = load_parameters(p / "parameters_Run1.yaml")
    s = RunStore(p / "res/run.zarr", mode="r")
    tab = pd.read_csv(case / "pairs.csv", dtype={"pair1": str, "pair2": str}).dropna()
    images = []
    positions = []
    velocity = []
    for r in tab.itertuples():
        t = r.frame
        x, ids = s.read_correspondences(t)
        order = [r.i, r.j]
        uv = np.array(
            [
                [a.x, a.y]
                for a in [
                    s.read_targets(c, t)[k] for c, k in enumerate(ids[order].max(0))
                ]
            ]
        )
        images.append(uv)
        positions.append(x[order].mean(0))
        estimates = []
        for rev in [False, True]:
            blocks = BlockSet(
                RunStore(case / str(rev) / "res/run.zarr", mode="r").root[
                    "linkage/ptv_is"
                ]
            )
            f = 101 - t if rev else t
            b = blocks.read(f)
            for ix in order:
                k = np.linalg.norm(b["pos"] - x[ix], axis=1).argmin()
                if b["prev"][k] >= 0 and b["next"][k] >= 0:
                    estimates.append(
                        (
                            blocks.read(f + 1)["pos"][b["next"][k]]
                            - blocks.read(f - 1)["pos"][b["prev"][k]]
                        )
                        * (-0.5 if rev else 0.5)
                    )
        velocity.append(np.mean(estimates, 0) if estimates else np.full(3, np.nan))
    xy = np.array(images)
    xx = np.array(positions)
    vv = np.array(velocity)
    print("Conflicts with adjacent speeds", np.isfinite(vv[:, 1]).sum())
    for name in ["current", "pose", "lens", "lens4"]:
        cams = (
            cs
            if name == "current"
            else [
                Calibration.from_file(
                    str(root / name / f"cam{i}.tif.ori"),
                    str(root / name / f"cam{i}.tif.addpar"),
                )
                for i in range(4)
            ]
        )
        delta = pair(xy, (cp, vp, cams))
        rms = np.array(
            [
                np.mean(
                    np.sum(
                        least_squares(
                            lambda x: (project(x[None], cams, cp)[0] - uv).ravel(), a
                        ).fun.reshape(4, 2)
                        ** 2,
                        1,
                    )
                )
                ** 0.5
                for a, uv in zip(xx, xy)
            ]
        )
        print(
            name,
            np.median(delta, 0),
            np.median(rms),
            np.sum(rms < tab.rms_px.to_numpy() - 1e-5),
        )
        tab[name + "_rms"] = rms
        tab[name + "_dy"] = delta[:, 1]
        if name in ("current", "lens"):
            for seq, fps in [(6, 100), (7, 150)]:
                d = np.load(root / f"data{seq}.npz")
                g = features(d, seq)[1]
                v = d["v"] * fps
                y = pair(d["xy"], (cp, vp, cams))
                tr = d["t"] <= 45
                b = np.array([fit(np.c_[g, v][tr], z[tr])[-3:] for z in y.T]) * 1000
                print(seq, "diagonal slopes, ms", np.diag(b).round(3))
                if seq == 6:
                    for j in [1, 2]:
                        coeff = fit(features(d, seq)[j][tr], y[tr, 1])
                        predicted = features(dict(x=xx, v=vv), 6)[j] @ coeff
                        print(
                            "predicted",
                            j,
                            np.nanmedian(predicted),
                            "error",
                            np.nanmedian(abs(delta[:, 1] - predicted)),
                        )
    tab["vy_mm_frame"] = vv[:, 1]
    tab.to_csv(root / "challenge.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
