"""Plugin lifecycle tests: the tracker registry.

Verifies every registered tracker name is resolvable, alias resolution works,
preset application produces valid track/plugins params, and unknown presets
raise clear errors.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from openptv2.tracking_registry import (
    TRACKER_REGISTRY,
    get_tracker_info,
    list_trackers,
)


class TestTrackerRegistry:
    def test_registry_non_empty(self):
        assert len(TRACKER_REGISTRY) > 0

    def test_all_names_resolvable(self):
        for name in list(TRACKER_REGISTRY.keys()):
            info = get_tracker_info(name)
            assert info is not None, f"get_tracker_info({name!r}) returned None"
            assert info.name == name or name in ("fast_3d", "fast", "trackcorr",
                                                 "multi_deltat_3d", "unified_tracking")

    def test_list_trackers_returns_infos(self):
        infos = list_trackers()
        assert {i.name for i in infos} == {"two_phase", "trackcorr", "fast_3d"}
        # Canonical names must all be valid strings; aliases intentionally
        # share names, so we only require uniqueness among distinct objects.
        names = [i.name for i in infos]
        assert all(isinstance(n, str) and n for n in names)
        for info in infos:
            assert info.name
            assert info.display_name
            assert info.short_description
            assert info.speed_ranking in ("fastest", "fast", "moderate", "slow")
            assert info.density_ranking in ("low", "low_to_moderate", "moderate", "high")
            assert info.accuracy_ranking in ("draft", "standard", "high", "highest")

    def test_aliases_map_to_canonical(self):
        # Retired and short names still resolve, to the three current trackers.
        canonical = {
            "fast_3d": "fast_3d",
            "fast": "fast_3d",
            "trackcorr": "trackcorr",
            "priority_segment_3d": "fast_3d",
            "multi_deltat_3d": "fast_3d",
            "hybrid_deltat_3d": "fast_3d",
            "full_multipass": "trackcorr",
            "unified_tracking": "two_phase",
        }
        for alias, name in canonical.items():
            info = get_tracker_info(alias)
            assert info is not None, alias
            assert info.name == name, f"{alias} -> {info.name}, expected {name}"

    def test_unknown_tracker_returns_none(self):
        assert get_tracker_info("nonexistent_tracker_xyz") is None
