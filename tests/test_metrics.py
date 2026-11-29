import unittest
from wideforge.metrics import (expert_utilization, load_balance_ratio,
                               coefficient_of_variation)


class TestMetrics(unittest.TestCase):
    def test_utilization(self):
        self.assertEqual(expert_utilization([1, 1, 0, 0]), 0.5)
        self.assertEqual(expert_utilization([]), 0.0)

    def test_load_balance(self):
        self.assertEqual(load_balance_ratio([2, 2, 2]), 1.0)
        self.assertEqual(load_balance_ratio([4, 1]), 0.25)

    def test_cv(self):
        self.assertEqual(coefficient_of_variation([1, 1, 1]), 0.0)
        self.assertGreater(coefficient_of_variation([1, 3, 5]), 0.0)


if __name__ == "__main__":
    unittest.main()
