"""Soft-threshold moment centroid (the branch's differentiable Stage 1-2) against the plain hard-threshold centroids.

    uv run python scripts/study_differentiable/centroid_estimators.py

Gaussian blobs (sigma 1.2 px) at random sub-pixel positions on a 9x9 patch with sensor noise; the error is the rms distance of the
estimated centre from the true one, for several peak amplitudes (noise sigma 3 grey of 255, as the renderer's default).
Numpy copies of the torch functions in openptv2.differentiable.centroiding (no torch needed)."""
import numpy as np

rng = np.random.default_rng(0)
H = W = 9
yy, xx = np.mgrid[0:H, 0:W].astype(float)


def blobs(n, amp, sigma=1.2, noise=3.0):
    cx = 4 + rng.uniform(-0.5, 0.5, n); cy = 4 + rng.uniform(-0.5, 0.5, n)
    img = amp * np.exp(-((xx[None] - cx[:, None, None]) ** 2 + (yy[None] - cy[:, None, None]) ** 2) / (2 * sigma ** 2))
    return img + rng.normal(0, noise, img.shape), np.c_[cx, cy]


def moment(p):
    m = p.sum((1, 2)).clip(1e-8)
    return np.c_[(p.sum(1) * xx[0]).sum(1) / m, (p.sum(2) * yy[:, 0]).sum(1) / m]


def hard(img, t):          # grey values above the threshold, weights = grey
    return moment(np.where(img > t, img, 0.0))


def hard_sub(img, t):      # weights = grey - threshold
    return moment(np.clip(img - t, 0, None))


def soft(img, t, sharp=15.0):   # the branch: sigmoid gate, image in [0, 1], then moment centroid
    s = img / 255.0
    return moment(s * (1 / (1 + np.exp(-sharp * (s - t / 255.0)))))


def softargmax(img, temp=0.05):
    s = img / 255.0
    w = np.exp((s - s.max((1, 2), keepdims=True)) / temp); w /= w.sum((1, 2), keepdims=True)
    return np.c_[(w.sum(1) * xx[0]).sum(1), (w.sum(2) * yy[:, 0]).sum(1)]


print(f"{'peak':>5} {'method':28s} " + " ".join(f"t={t:<4d}" for t in (0, 10, 20, 40, 80)))
for amp in (30, 60, 120, 220):
    img, c = blobs(4000, amp)
    rows = {
        "hard threshold (grey weights)": [np.sqrt(((hard(img, t) - c) ** 2).sum(1).mean()) for t in (0, 10, 20, 40, 80)],
        "hard threshold, grey - t": [np.sqrt(((hard_sub(img, t) - c) ** 2).sum(1).mean()) for t in (0, 10, 20, 40, 80)],
        "soft gate (branch), moment": [np.sqrt(((soft(img, t) - c) ** 2).sum(1).mean()) for t in (0, 10, 20, 40, 80)],
    }
    for k, v in rows.items():
        print(f"{amp:5d} {k:28s} " + " ".join(f"{x:6.3f}" for x in v))
    print(f"{amp:5d} {'soft-argmax T=0.05 (branch)':28s} {np.sqrt(((softargmax(img) - c) ** 2).sum(1).mean()):6.3f}")
