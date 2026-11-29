import unittest
from wideforge.cluster import plan_parallelism, estimate_comm_bytes, ParallelPlan
from wideforge.errors import ClusterError


class TestCluster(unittest.TestCase):
    def test_plan_valid_8192(self):
        plan = plan_parallelism(8192, 45, 256)
        self.assertTrue(plan.valid)
        self.assertEqual(plan.dp * plan.tp * plan.pp * plan.ep, 8192)

    def test_plan_single_device(self):
        plan = plan_parallelism(1, 45, 256)
        self.assertEqual((plan.dp, plan.tp, plan.pp, plan.ep), (1, 1, 1, 1))

    def test_pp_not_exceed_layers(self):
        plan = plan_parallelism(8192, 8, 256)
        self.assertLessEqual(plan.pp, 8)

    def test_comm_bytes(self):
        plan = ParallelPlan(2048, 1, 4, 1, 8192)
        comm = estimate_comm_bytes(plan, 4096, 4096)
        for k in ("dp", "tp", "pp", "ep"):
            self.assertIn(k, comm)
            self.assertGreaterEqual(comm[k], 0.0)

    def test_invalid(self):
        with self.assertRaises(ClusterError):
            plan_parallelism(0, 45, 256)


if __name__ == "__main__":
    unittest.main()
