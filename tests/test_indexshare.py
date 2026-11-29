import unittest
from wideforge.indexshare import IndexShareScheduler, IndexShareConfig


class TestIndexShare(unittest.TestCase):
    def test_refresh_pattern(self):
        iss = IndexShareScheduler(IndexShareConfig(refresh=4))
        self.assertTrue(iss.needs_refresh(0).refresh)
        self.assertTrue(iss.needs_refresh(4).refresh)
        self.assertFalse(iss.needs_refresh(1).refresh)
        self.assertEqual(iss.needs_refresh(1).reused_from, 0)
        self.assertEqual(iss.needs_refresh(5).reused_from, 4)

    def test_amortization(self):
        iss = IndexShareScheduler(IndexShareConfig(refresh=4))
        self.assertEqual(iss.index_build_amortization(), 4.0)

    def test_staleness(self):
        iss = IndexShareScheduler(IndexShareConfig(refresh=4))
        self.assertEqual(iss.staleness(3), 3)
        self.assertEqual(iss.staleness(4), 0)

    def test_invalid_refresh(self):
        with self.assertRaises(ValueError):
            IndexShareScheduler(IndexShareConfig(refresh=0))


if __name__ == "__main__":
    unittest.main()
