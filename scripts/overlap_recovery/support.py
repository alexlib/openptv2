"""Check for light along the projected path, including unresolved components."""

from functools import lru_cache

import cv2
import numpy as np
import yaml


def view_reader(run_dir):
    cfg = yaml.safe_load((run_dir / "parameters_Run1.yaml").read_text())
    pattern = cfg["sequence"]["base_name"][0]
    order = cfg["ptv"].get("splitter_order") or [0, 1, 3, 2]

    @lru_cache(maxsize=6)
    def views(t):
        raw = cv2.imread(str(run_dir / (pattern % t)), cv2.IMREAD_UNCHANGED)
        if (
            raw is None
            or raw.ndim != 2
            or raw.dtype != np.uint8
            or any(n % 2 for n in raw.shape)
        ):
            raise ValueError(f"Expected even-sized 8-bit frame {t}")
        h, w = raw.shape
        return (
            raw.reshape(2, h // 2, 2, w // 2)
            .transpose(0, 2, 1, 3)
            .reshape(4, h // 2, w // 2)
        )

    return views, order


def path_evidence(run_dir, pixels):
    views, order = view_reader(run_dir)

    def cost(f, i, g, j):
        # Short gaps only. Interpolate the two measured centroids within
        # each shared view. Do not assign the full merged flux to a tracer.
        a, b = pixels[f][i] - 0.5, pixels[g][j] - 0.5
        penalties = []
        for t in range(f + 1, g):
            images = views(t)
            _, h, w = images.shape
            for cam, (x, y) in enumerate(a + (b - a) * ((t - f) / (g - f))):
                if not (3 <= x < w - 4 and 3 <= y < h - 4):
                    continue
                u, v = round(x), round(y)
                patch = images[order[cam], v - 3 : v + 4, u - 3 : u + 4]
                background = np.median(patch)
                light = float(patch[3, 3]) - background
                penalties.append(1 - min(max(light, 0) / 100, 1))
        return float(np.mean(penalties)) if penalties else np.nan

    return cost
