"""Truth-only evaluation of Synthetic-CompleteTest reconstructions at 5000 fps.

Evaluate after reconstruction. An adjacent link is implied by repeating a
nonnegative track ID in consecutive frames. Negative IDs are untracked points.
Each omitted frame inside the evaluation interval is scored as empty.
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree


def _match(pred, actual, tol):
    """Maximum count, then minimum total distance. Return truth rows or -1."""
    n, m = len(pred), len(actual)
    match = np.full(n, -1, dtype=int)
    if not n or not m:
        return match
    graph = cKDTree(pred).sparse_distance_matrix(
        cKDTree(actual), tol, output_type="coo_matrix"
    )
    # Lock disjoint pairs before solving the much smaller ambiguous graph.
    isolated = (np.bincount(graph.row)[graph.row] == 1) & (
        np.bincount(graph.col)[graph.col] == 1
    )
    match[graph.row[isolated]] = graph.col[isolated]
    if isolated.all():
        return match
    source, r = np.unique(graph.row[~isolated], return_inverse=True)
    target, c = np.unique(graph.col[~isolated], return_inverse=True)
    n, m = len(source), len(target)
    # One saved dummy dominates any distance trade because real costs lie in [1,2].
    rows = np.arange(n)
    cost = csr_matrix(
        (
            np.r_[1 + graph.data[~isolated] / tol, np.full(n, 2 * min(m, n) + 1)],
            (np.r_[r, rows], np.r_[c, rows + m]),
        ),
        shape=(n, m + n),
    )
    i, j = min_weight_full_bipartite_matching(cost)
    match[source[i[j < m]]] = target[j[j < m]]
    return match


def _ratio(n, d):
    return float(n / d) if d else None


def _summary(values):
    a = np.asarray(values, dtype=float)
    if not a.size:
        return dict(n=0, median=None, p95=None, p99=None, rmse=None)
    median, p95, p99 = np.percentile(a, [50, 95, 99]).tolist()
    return dict(
        n=len(a), median=median, p95=p95, p99=p99, rmse=float(np.sqrt(np.mean(a * a)))
    )


def _tail(eligible, retained, measured):
    """Compare sample selection separately from derivative distortion."""
    truth, subset, pred = [np.asarray(x) for x in (eligible, retained, measured)]

    def p99(a):
        return float(np.percentile(a, 99)) if len(a) else None

    threshold = p99(truth)
    n = int(np.sum(truth >= threshold)) if len(truth) else 0
    keep = int(np.sum(subset >= threshold)) if len(subset) else 0
    return dict(
        true_p99_m_s2=threshold,
        retained_true_p99_m_s2=p99(subset),
        measured_p99_m_s2=p99(pred),
        eligible_tail=n,
        retained_tail=keep,
        tail_recall=_ratio(keep, n),
        measured_to_retained_p99=_ratio(p99(pred), p99(subset)),
    )


def evaluate(frames, truth, tol=0.5):
    """Score {frame: (integer track IDs, xyz mm)} over its inclusive span.

    Switches are predicted adjacent links between distinct matched particles.
    Unknown links have at least one unmatched endpoint. Fragmentations count
    extra matched runs per recovered true particle, split by missing points
    or a change of track. Derivatives require three consecutive matches on
    one track to the same true particle. Errors are Euclidean norms relative
    to the stored SI velocities and material accelerations at the centre.
    Without both SI fields derivative summaries remain empty.
    Undefined ratios and empty distribution summaries use JSON null.
    """
    if not frames or min(frames) < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Expected one-based frame span and positive finite tolerance")
    first, last = int(min(frames)), int(max(frames))
    times = truth["frame"]
    selection = np.flatnonzero((times >= first) & (times <= last))
    selection = selection[np.argsort(times[selection], kind="stable")]
    bounds = np.searchsorted(times[selection], np.arange(first, last + 2))
    pred_points = pred_links = correct_links = switches = true_links = 0
    recovered = set()
    seen = set()
    errors = []
    velocity_errors = []
    acc_errors = []
    nt = nr = 0
    derivatives = "vel_m_s" in truth and "acc_m_s2" in truth
    eligible = []
    retained = []
    measured = []
    prev_tracks = {}
    prev_truth = {}
    older_truth = {}
    prev_matches = {}
    older_matches = {}
    lost_endpoints = broken_links = 0
    for frame, lo, hi in zip(range(first, last + 1), bounds[:-1], bounds[1:]):
        ti = selection[lo:hi]
        actual = truth["pos_mm"][ti]
        ids = truth["particle_id"][ti].tolist()
        current_truth = dict(zip(ids, ti))
        if len(current_truth) != len(ids):
            raise ValueError("Duplicate truth identity within frame")
        seen.update(ids)
        track, xyz = frames.get(frame, (np.empty(0, int), np.empty((0, 3))))
        track = np.asarray(track)
        xyz = np.asarray(xyz, dtype=float)
        if (
            track.ndim != 1
            or xyz.shape != (len(track), 3)
            or (track.size and not np.issubdtype(track.dtype, np.integer))
        ):
            raise ValueError("Expected integer track vector and n by 3 points")
        pred_points += len(track)
        match = _match(xyz, actual, tol)
        matched = match >= 0
        errors.extend(np.linalg.norm(xyz[matched] - actual[match[matched]], axis=1))
        tracks = {}
        matches = {}
        for i, k in enumerate(track.tolist()):
            p = ids[match[i]] if matched[i] else None
            if p is not None:
                matches[p] = (k, xyz[i])
            if k < 0:
                continue
            if k in tracks:
                raise ValueError("Duplicate track identity within frame")
            tracks[k] = p
            if k in prev_tracks:
                pred_links += 1
                q = prev_tracks[k]
                if p is not None and q is not None:
                    if p == q:
                        correct_links += 1
                    else:
                        switches += 1
        recovered.update(matches)
        common = current_truth.keys() & prev_truth.keys()
        true_links += len(common)
        paired = common & matches.keys() & prev_matches.keys()
        lost_endpoints += len(common) - len(paired)
        broken_links += sum(
            matches[p][0] < 0 or matches[p][0] != prev_matches[p][0] for p in paired
        )
        triples = common & older_truth.keys()
        nt += len(triples)
        if derivatives and triples:
            center = [prev_truth[p] for p in triples]
            eligible.extend(np.linalg.norm(truth["acc_m_s2"][center], axis=1))
        valid = [
            p
            for p in paired & older_matches.keys()
            if matches[p][0] >= 0
            and matches[p][0] == prev_matches[p][0] == older_matches[p][0]
        ]
        nr += len(valid)
        if derivatives and valid:
            center = [prev_truth[p] for p in valid]
            x0, x1, x2 = [
                np.stack([mapping[p][1] for p in valid])
                for mapping in (older_matches, prev_matches, matches)
            ]
            v = (x2 - x0) * (5000 * 1e-3 / 2)
            a = (x2 - 2 * x1 + x0) * (5000**2 * 1e-3)
            v0 = truth["vel_m_s"][center]
            a0 = truth["acc_m_s2"][center]
            velocity_errors.extend(np.linalg.norm(v - v0, axis=1))
            acc_errors.extend(np.linalg.norm(a - a0, axis=1))
            retained.extend(np.linalg.norm(a0, axis=1))
            measured.extend(np.linalg.norm(a, axis=1))
        older_matches, prev_matches = prev_matches, matches
        older_truth, prev_truth = prev_truth, current_truth
        prev_tracks = tracks
    n = len(errors)
    return dict(
        true_points=len(selection),
        pred_points=pred_points,
        matched_points=n,
        missed_points=len(selection) - n,
        unmatched_points=pred_points - n,
        point_recall=_ratio(n, len(selection)),
        point_precision=_ratio(n, pred_points),
        true_links=true_links,
        pred_links=pred_links,
        correct_links=correct_links,
        link_recall=_ratio(correct_links, true_links),
        link_precision=_ratio(correct_links, pred_links),
        switches=switches,
        unknown_links=pred_links - correct_links - switches,
        missing_endpoint_links=lost_endpoints,
        broken_links=broken_links,
        true_particles=len(seen),
        recovered_particles=len(recovered),
        fragmentations=n - correct_links - len(recovered),
        eligible_triples=nt,
        correct_triples=nr,
        triple_recall=_ratio(nr, nt),
        position_error_mm=_summary(errors),
        velocity_error_m_s=_summary(velocity_errors),
        acceleration_error_m_s2=_summary(acc_errors),
        acceleration_tail=_tail(eligible, retained, measured),
    )
