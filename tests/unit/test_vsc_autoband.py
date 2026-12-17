"""Twist 5: the epipolar band measured from the matches."""

import numpy as np
import pytest

from openptv2.vsc import benchmark as bench
from openptv2.vsc.autoband import band_from, epipolar_distances

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def scene():
    setup = bench.cavity_setup()
    points = bench.volume_points(setup, 300, seed=2)
    quads = setup.rig.project(points)
    return setup, quads[np.isfinite(quads).all(axis=(1, 2))]


def test_exact_matches_lie_on_their_epipolar_lines(scene):
    setup, quads = scene
    d = epipolar_distances(quads, setup.rig.cals, setup.rig.cpar, setup.vpar)
    assert d.shape == (len(quads), 6) and np.median(d) < 0.1


def test_the_band_grows_with_the_noise(scene):
    setup, quads = scene
    rng = np.random.default_rng(0)
    small, large = (band_from(quads + rng.normal(0, s, quads.shape), setup.rig.cals, setup.rig.cpar, setup.vpar)
                    for s in (0.1, 0.3))
    assert 0.2 < small < large and 2.0 < large / small < 3.5


def test_candidate_distances_have_the_sign_of_the_epipolar_offsets(scene):
    from openptv2 import rectify
    from openptv2.vsc.autoband import candidate_distances

    setup, quads = scene
    rng = np.random.default_rng(1)
    a, b = quads[:5, 0] + rng.normal(0, 0.5, (5, 2)), quads[:5, 1]
    cals, cpar = setup.rig.cals, setup.rig.cpar
    z = (setup.vpar.Zmin_lay[0], setup.vpar.Zmax_lay[0])
    _, want, _, _ = rectify.epipolar_offsets(a, b, cals[0], cals[1], cpar, z)
    got = [candidate_distances(a[k : k + 1], b[k : k + 1], cals[0], cals[1], cpar, z) for k in range(5)]
    assert np.allclose([g[0] for g in got], want)


def test_the_band_from_all_candidates_sees_the_noise_and_the_offset_through_clutter():
    """No matching: blob noise 0.05 px, camera 1 turned a little, and as many stray blobs as particles in every camera.
    The peak's offset and width are those of the true pairs (the cavity rig's straight-segment lines leave up to
    0.05 px even with exact cameras). No blobs are merged here, so the peak is one hump (no sharp part over a broad
    one), and the band is the largest offset + 3 x its width."""
    import copy

    from openptv2 import rectify
    from openptv2.vsc.autoband import band_from_candidates

    setup = bench.cavity_setup()
    cals, cpar = setup.rig.cals, setup.rig.cpar
    z = (setup.vpar.Zmin_lay[0], setup.vpar.Zmax_lay[0])
    rng = np.random.default_rng(3)
    blobs, quads = [], []
    for f in range(4):
        q = setup.rig.project(bench.volume_points(setup, 1500, seed=10 + f))
        q = q + rng.normal(0, 0.05, q.shape)
        quads.append(q)
        frame = []
        for c in range(4):
            seen = q[:, c][np.isfinite(q[:, c, 0])]
            lo, hi = np.nanmin(seen, axis=0), np.nanmax(seen, axis=0)
            frame.append(np.vstack([seen, rng.uniform(lo, hi, seen.shape)]))
        blobs.append(frame)
    quads = np.concatenate(quads)
    full = np.isfinite(quads[..., 0]).all(axis=1)

    def truth(a, b, cals):
        _, s, _, _ = rectify.epipolar_offsets(quads[full, a], quads[full, b], cals[a], cals[b], cpar, z)
        return np.median(s), np.std(s)

    band, peaks = band_from_candidates(blobs, cals, cpar, z)
    for (a, b), p in peaks.items():
        centre, spread = truth(a, b, cals)
        assert not p.two_parts
        assert p.centre == pytest.approx(centre, abs=0.01)
        assert p.sharp == pytest.approx(spread, rel=0.15)
    assert band == pytest.approx(max(abs(p.centre) for p in peaks.values())
                                 + 3.0 * np.median([p.single for p in peaks.values()]))
    assert 0.2 < band < 0.4

    off = [copy.deepcopy(c) for c in cals]
    off[1].set_angles(np.array(off[1].get_angles(), float) + [0.0003, 0.0, 0.0])
    band_off, peaks_off = band_from_candidates(blobs, off, cpar, z)
    centre, _ = truth(0, 1, off)
    assert abs(centre) > 1.0
    assert peaks_off[(0, 1)].centre == pytest.approx(centre, abs=0.02)
    assert band_off == pytest.approx(abs(centre) + band - max(abs(p.centre) for p in peaks.values()), abs=0.1)


def test_a_sharp_part_over_a_broad_one_is_told_from_one_hump():
    """Single blobs (sharp, 0.05 px) and blobs merged with neighbours (broad, 0.4 px) over a floor of wrong candidates,
    as in dense images: two parts. The broad part alone: one hump."""
    from openptv2.vsc.autoband import candidate_peak

    rng = np.random.default_rng(4)
    floor = rng.uniform(-4, 4, 40000)
    sharp, broad = rng.normal(0.1, 0.05, 6000), rng.normal(0.1, 0.4, 4000)
    two = candidate_peak(np.concatenate([floor, sharp, broad]))
    assert two.two_parts and two.sharp == pytest.approx(0.05, abs=0.01) and two.centre == pytest.approx(0.1, abs=0.01)
    one = candidate_peak(np.concatenate([floor, broad]))
    assert not one.two_parts and one.sharp == pytest.approx(0.4, abs=0.05)
