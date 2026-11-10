# Description: Unit tests for its2s.seeds.derive_seed, the per-series seed
#   utility: deterministic, and different for a different marker or a
#   different global seed.
# Usage: pytest tests/test_seeds.py
# Dependencies: pytest


class TestDeriveSeed:

    def test_derive_seed_deterministic(self):
        from its2s.seeds import derive_seed
        s1 = derive_seed(42, "series_a")
        s2 = derive_seed(42, "series_a")
        assert s1 == s2

    def test_derive_seed_different_markers(self):
        from its2s.seeds import derive_seed
        s1 = derive_seed(42, "series_a")
        s2 = derive_seed(42, "series_b")
        assert s1 != s2

    def test_derive_seed_different_global(self):
        from its2s.seeds import derive_seed
        s1 = derive_seed(42, "series_a")
        s2 = derive_seed(99, "series_a")
        assert s1 != s2
