"""Paired audit of recovery and rank-only changes."""

from scripts.overlap_recovery.audit import conflicts, difference, recovered


def test_endpoint_conflicts_exclude_disjoint_and_identical_links():
    left = {(1, 0, 3, 0), (1, 1, 3, 1), (1, 2, 3, 2), (1, 3, 3, 3)}
    right = {(1, 0, 3, 0), (1, 1, 3, 5), (1, 6, 3, 2), (1, 7, 3, 7)}
    assert conflicts(left, right) == {"sources": 1, "targets": 1}


def test_rank_only_requires_all_bridges_in_the_other_full_list():
    event = (1, 0, 6, 42, 2)
    ids = {t: [42] for t in range(1, 7)}
    base = {(3, 0, 4, 0)}
    joins = {(1, 0, 3, 0), (4, 0, 6, 0)}
    a = recovered([event], ids, base, joins)
    assert a == {event: joins}
    assert difference(a, {}, joins) == {"events": 1, "frames": 2, "rank_only": 1}
    assert difference(a, {}, {(1, 0, 3, 0)})["rank_only"] == 0
    assert difference(a, a, joins)["events"] == 0


def test_unknown_switched_and_overshot_paths_do_not_count():
    ids = {1: [1], 3: [1], 5: [1]}
    joins = {(1, 0, 3, 0), (3, 0, 5, 0)}
    assert not recovered([(1, 0, 4, 1, 2), (1, None, 5, 1, 2)], ids, set(), joins)
    for bad in (-1, 2):
        ids[3] = [bad]
        assert not recovered([(1, 0, 5, 1, 2)], ids, set(), joins)
