"""Joint sparse fit of trajectory knots across time and calibrated cameras.

Discrete identities and blob membership are fixed during this solve. The time
penalty is the second difference of the knots, not a physical force model.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def measurements(uv, coupled, brightness=None):
    """Repeated centroids at a camera/time denote a shared observation."""
    n, t, c, _ = uv.shape
    idx = np.flatnonzero(np.isfinite(uv).all(axis=3).ravel())
    z = uv.reshape(-1, 2)[idx]
    if coupled:
        _, first, group = np.unique(
            np.column_stack((idx % (t * c), z)),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        group = group.ravel()
        flux = (
            np.ones(len(idx))
            if brightness is None
            else np.asarray(brightness).ravel()[idx]
        )
        if np.any(~np.isfinite(flux)) or np.any(flux <= 0):
            raise ValueError("brightness must be finite and positive")
        w = flux / np.bincount(group, weights=flux)[group]
        pool = sparse.csr_matrix((w, (group, idx)), shape=(len(first), n * t * c))
        return pool, z[first]
    return sparse.csr_matrix(
        (np.ones(len(idx)), (np.arange(len(idx)), idx)), shape=(len(idx), n * t * c)
    ), z


def optimize(
    x0, uv, project, strength=2.0, coupled=True, brightness=None, iterations=3
):
    """Return N x T x 3 mm coordinates. NaNs in uv mark unavailable views."""
    x0 = np.asarray(x0, float)
    uv = np.asarray(uv, float)
    if x0.ndim != 3 or x0.shape[2] != 3 or not np.isfinite(x0).all():
        raise ValueError("Expected finite 3D knots")
    n, t, _ = x0.shape
    if t < 3 or uv.shape != (n, t, 4, 2) or strength < 0 or iterations < 1:
        raise ValueError("Invalid window or penalty")
    pool, y = measurements(uv, coupled, brightness)
    if not len(y):
        raise ValueError("No camera observations")
    # A local projection Jacobian is fixed over the small displacement from x0.
    start = x0.reshape(-1, 3)
    base = project(start)
    jac = np.stack(
        [(project(start + d) - base) / 0.0001 for d in np.eye(3) * 0.0001], axis=-1
    )
    if not np.isfinite(jac).all():
        raise ValueError("Nonfinite camera projection")
    scale = np.median(np.linalg.norm(jac, axis=-1))
    if scale <= 0:
        raise ValueError("Degenerate calibration")
    mat = sparse.bsr_matrix(
        (jac.reshape(-1, 8, 3), np.arange(n * t), np.arange(n * t + 1)),
        shape=(n * t * 8, n * t * 3),
    )
    design = sparse.kron(pool, sparse.eye(2), format="csr") @ mat.tocsr()
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(t - 2, t))
    reg = sparse.kron(sparse.eye(n), sparse.kron(d2, sparse.eye(3)), format="csr")
    smooth = (scale * strength) ** 2 * (reg.T @ reg)
    anchor = sparse.eye(n * t * 3, format="csr") * (0.025 * scale) ** 2
    x = start.copy()
    for step in range(iterations):
        pred = project(x) if step else base
        resid = y - pool @ pred.reshape(-1, 2)
        # Huber IRLS on the radial image residual in pixels.
        w = np.minimum(1.0, 0.3 / np.maximum(np.linalg.norm(resid, axis=1), 1e-12))
        jt = design.T @ sparse.diags(w.repeat(2))
        rhs = jt @ resid.ravel() - smooth @ x.ravel() - anchor @ (x - start).ravel()
        update = spsolve((jt @ design + smooth + anchor).tocsc(), rhs)
        x += update.reshape(-1, 3)
    return x.reshape(n, t, 3)
