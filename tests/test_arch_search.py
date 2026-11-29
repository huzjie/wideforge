import unittest
from dataclasses import replace
from wideforge.arch import xing41_preview
from wideforge.hardware import ascend_910c, nvidia_h100
from wideforge.arch_search import (search_wide_shallow, evaluate_candidate,
                                   _solve_expert_hidden)


class TestArchSearch(unittest.TestCase):
    def test_wide_beats_narrow_on_ascend(self):
        base = xing41_preview()
        hw = ascend_910c()
        l45 = replace(base, n_layers=45, expert_hidden=_solve_expert_hidden(base, 45))
        l60 = replace(base, n_layers=60, expert_hidden=_solve_expert_hidden(base, 60))
        t45 = evaluate_candidate(l45, hw).throughput
        t60 = evaluate_candidate(l60, hw).throughput
        self.assertGreater(t45, t60 * 1.05)  # 至少 5% 增益

    def test_ascend_advantage_bigger_than_h100(self):
        base = xing41_preview()
        l45 = replace(base, n_layers=45, expert_hidden=_solve_expert_hidden(base, 45))
        l60 = replace(base, n_layers=60, expert_hidden=_solve_expert_hidden(base, 60))
        gain = lambda hw: evaluate_candidate(l45, hw).throughput / evaluate_candidate(l60, hw).throughput
        self.assertGreater(gain(ascend_910c()), gain(nvidia_h100()))

    def test_search_sorted(self):
        res = search_wide_shallow(xing41_preview(), ascend_910c())
        self.assertEqual(res[0].spec.n_layers, min(c.spec.n_layers for c in res))
        self.assertGreaterEqual(res[0].throughput, res[-1].throughput)


if __name__ == "__main__":
    unittest.main()
