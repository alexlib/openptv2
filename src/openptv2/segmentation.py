"""Streamlined target recognition and binarization."""

from collections import deque
from typing import Any, cast

import numpy as np

from openptv2.algorithms.tracking_frame_buf import Target, TargetArray

CORRES_NONE = -1


def _empty_target() -> Target:
    return Target(pnr=1, x=1.0, y=1.0, n=1, nx=1, ny=1, sumg=1, tnr=CORRES_NONE)


def _vectorized_targ_rec(
    img,
    gvthres,
    discont,
    nnmin,
    nnmax,
    nxmin,
    nxmax,
    nymin,
    nymax,
    sumg_min,
    xmin,
    xmax,
    ymin,
    ymax,
    pixels_out=None,
):
    """Reference (pure NumPy/Python) target recognition. With ``pixels_out`` (a list) the pixel coordinates and
    grey values of every accepted blob are appended as an ``(n, 3)`` array ``(x, y, grey)``, in target order."""
    img_u8 = np.asarray(img, dtype=np.uint8)
    imy, imx = img_u8.shape

    if xmax < 0:
        xmax = imx - 1
    if ymax < 0:
        ymax = imy - 1

    xmin = max(int(xmin), 1)
    ymin = max(int(ymin), 1)
    xmax = min(int(xmax), imx - 1)
    ymax = min(int(ymax), imy - 1)

    if xmin >= xmax or ymin >= ymax:
        return [_empty_target()]

    img0 = img_u8.copy()
    interior = img_u8[ymin:ymax, xmin:xmax]
    local_max = (
        (interior > gvthres)
        & (interior >= img_u8[ymin:ymax, xmin - 1 : xmax - 1])
        & (interior >= img_u8[ymin:ymax, xmin + 1 : xmax + 1])
        & (interior >= img_u8[ymin - 1 : ymax - 1, xmin:xmax])
        & (interior >= img_u8[ymin + 1 : ymax + 1, xmin:xmax])
        & (interior >= img_u8[ymin - 1 : ymax - 1, xmin - 1 : xmax - 1])
        & (interior >= img_u8[ymin + 1 : ymax + 1, xmin - 1 : xmax - 1])
        & (interior >= img_u8[ymin - 1 : ymax - 1, xmin + 1 : xmax + 1])
        & (interior >= img_u8[ymin + 1 : ymax + 1, xmin + 1 : xmax + 1])
    )
    peak_coords = np.argwhere(local_max)
    if peak_coords.size == 0:
        return [_empty_target()]

    targets: list[Target] = []
    for py, px in peak_coords:
        i = int(py + ymin)
        j = int(px + xmin)
        gv = int(img_u8[i, j])
        if int(img0[i, j]) <= gvthres:
            continue

        sumg = gv
        img0[i, j] = 0
        xa = xb = j
        ya = yb = i
        x_weighted = float(j) * float(gv - gvthres)
        y_weighted = float(i) * float(gv - gvthres)
        numpix = 1
        waitlist = deque([(j, i)])
        blob_px = [(j, i, gv)] if pixels_out is not None else None

        while waitlist:
            wx, wy = waitlist.popleft()
            gvref = int(img_u8[wy, wx])

            for xn, yn in ((wx - 1, wy), (wx + 1, wy), (wx, wy - 1), (wx, wy + 1)):
                if xn < xmin or xn >= xmax or yn < ymin or yn >= ymax:
                    continue

                gv4 = int(img0[yn, xn])
                if (
                    gv4 > gvthres
                    and gv4 <= gvref + discont
                    and gvref + discont >= int(img_u8[yn - 1, xn])
                    and gvref + discont >= int(img_u8[yn + 1, xn])
                    and gvref + discont >= int(img_u8[yn, xn - 1])
                    and gvref + discont >= int(img_u8[yn, xn + 1])
                ):
                    sumg += gv4
                    img0[yn, xn] = 0
                    xa = min(xa, xn)
                    xb = max(xb, xn)
                    ya = min(ya, yn)
                    yb = max(yb, yn)
                    x_weighted += float(xn) * float(gv4 - gvthres)
                    y_weighted += float(yn) * float(gv4 - gvthres)
                    numpix += 1
                    if blob_px is not None:
                        blob_px.append((xn, yn, gv4))
                    if numpix <= nnmax:
                        waitlist.append((xn, yn))

        if xa == xmin - 1 or ya == ymin - 1 or xb == xmax + 1 or yb == ymax + 1:
            continue

        nx = xb - xa + 1
        ny = yb - ya + 1
        if (
            nnmin <= numpix <= nnmax
            and nxmin <= nx <= nxmax
            and nymin <= ny <= nymax
            and sumg > sumg_min
        ):
            sumg_adj = sumg - numpix * gvthres
            if sumg_adj > 0:
                x = x_weighted / float(sumg_adj) + 0.5
                y = y_weighted / float(sumg_adj) + 0.5
            else:
                x = float(j) + 0.5
                y = float(i) + 0.5

            if pixels_out is not None:
                pixels_out.append(np.asarray(blob_px, dtype=float))
            targets.append(
                Target(
                    pnr=len(targets),
                    x=x,
                    y=y,
                    n=numpix,
                    nx=nx,
                    ny=ny,
                    sumg=sumg,
                    tnr=CORRES_NONE,
                )
            )

    return targets if targets else [_empty_target()]


def target_recognition(img, tpar, cam, cpar, subrange_x=None, subrange_y=None):
    """Recognize targets in image using segmentation."""
    from openptv2.algorithms.track_kernels_batch import targ_rec_fast

    imx, imy = cpar.get_image_size()

    if subrange_x is None:
        xmin, xmax = 1, imx - 1
    else:
        xmin, xmax = subrange_x

    if subrange_y is None:
        ymin, ymax = 1, imy - 1
    else:
        ymin, ymax = subrange_y

    img_u8 = np.ascontiguousarray(img, dtype=np.uint8)
    if img_u8.ndim != 2:
        raise ValueError(f"img must be a 2D array, got shape {img_u8.shape}")
    h, w = img_u8.shape
    xmin, xmax = int(xmin), int(xmax)
    ymin, ymax = int(ymin), int(ymax)
    if not (1 <= xmin < xmax <= w - 1 and 1 <= ymin < ymax <= h - 1):
        raise ValueError(
            f"Invalid search window x=[{xmin}, {xmax}), y=[{ymin}, {ymax}) "
            f"for image shape ({h}, {w}); bounds must satisfy "
            f"1 <= xmin < xmax <= {w - 1} and 1 <= ymin < ymax <= {h - 1}"
        )
    img0 = img_u8.copy()

    nnmin = int(tpar.get_pixel_count_bounds()[0])
    nnmax = int(tpar.get_pixel_count_bounds()[1])
    # Room for every target the window can hold: each has at least nnmin pixels
    # of its own. A fixed 10000 used to cut dense images off there, silently,
    # keeping the top of the image (np.empty commits only the pages written).
    max_targets = max(1, (xmax - xmin) * (ymax - ymin) // max(nnmin, 1))
    n, xs, ys, ns, nxs, nys, sumgs = cast(Any, targ_rec_fast)(
        img_u8,
        img0,
        gvthres=int(tpar.get_grey_thresholds()[cam]),
        discont=int(tpar.get_max_discontinuity()),
        nnmin=nnmin,
        nnmax=nnmax,
        nxmin=int(tpar.get_xsize_bounds()[0]),
        nxmax=int(tpar.get_xsize_bounds()[1]),
        nymin=int(tpar.get_ysize_bounds()[0]),
        nymax=int(tpar.get_ysize_bounds()[1]),
        sumg_min=int(tpar.get_min_sum_grey()),
        xmin=int(xmin),
        ymin=int(ymin),
        xmax=int(xmax),
        ymax=int(ymax),
        max_targets=max_targets,
    )

    if n == 0:
        return TargetArray([_empty_target()])

    targets = [
        Target(
            pnr=i,
            x=float(xs[i]),
            y=float(ys[i]),
            n=int(ns[i]),
            nx=int(nxs[i]),
            ny=int(nys[i]),
            sumg=int(sumgs[i]),
            tnr=CORRES_NONE,
        )
        for i in range(n)
    ]
    tarr = TargetArray(targets)
    tarr.sort_y()
    return tarr


from openptv2.algorithms.segmentation import detect_targets_batch_parallel  # noqa: E402

__all__ = ["target_recognition", "detect_targets_batch_parallel"]


def targ_rec_scaled(
    img: Any, *args: Any, scaling: dict | None = None, **kwargs: Any
) -> Any:
    """``targ_rec`` for images that are not already uint8.

    The compiled kernel is typed ``uchar[:, ::1]`` and rejects anything else, so
    a 16-bit frame cannot reach it.  This converts first, by the rule from
    :func:`openptv2.image_scaling.from_parameters`, then calls it.

    Note what this does NOT do: thresholds stay on the 0-255 scale of the
    converted image.  Giving ``targ_rec`` native 16-bit thresholds means a
    fused-type kernel and re-reading every threshold in every parameter file --
    a separate piece of work, gated on the parity suite.  See
    docs/plans/archive/2026-08-31-16bit-image-handling.md step 3.
    """
    import numpy as np

    from openptv2.algorithms.segmentation import targ_rec as _targ_rec
    from openptv2.image_scaling import to_uint8

    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        rule = scaling or {"mode": "fixed"}
        arr = to_uint8(
            arr, rule.get("mode", "fixed"), lo=rule.get("lo"), hi=rule.get("hi")
        )
    return cast(Any, _targ_rec)(arr, *args, **kwargs)
