import statistics
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from backtest_pitfalls import (  # noqa: E402
    breakeven_cost_bps,
    check_execution_lag,
    check_feature_timestamps,
    cost_sensitivity,
    parameter_stability,
    split_evaluate,
    walk_forward_splits,
)


class TestLeakage(unittest.TestCase):
    def test_feature_leak_detected(self):
        r = check_feature_timestamps([1, 2, 3], [0, 1, 2])
        self.assertFalse(r.ok)
        self.assertEqual(len(r.violations), 3)

    def test_clean_feature_passes(self):
        r = check_feature_timestamps([0, 1, 2], [1, 2, 3])
        self.assertTrue(r.ok)

    def test_same_bar_fill_flagged(self):
        r = check_execution_lag([10, 20], [10, 21])
        self.assertEqual(len(r.violations), 1)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            check_feature_timestamps([1], [1, 2])


class TestSplit(unittest.TestCase):
    def test_split_preserves_order(self):
        data = [1.0] * 70 + [0.0] * 30
        res = split_evaluate(data, statistics.fmean, 0.7)
        self.assertEqual(res.in_sample, 1.0)
        self.assertEqual(res.out_of_sample, 0.0)
        self.assertEqual(res.degradation, 0.0)

    def test_walk_forward(self):
        splits = walk_forward_splits(100, n_splits=3)
        self.assertEqual(len(splits), 3)
        self.assertEqual(splits[-1][2], 100)
        for train_start, test_start, test_end in splits:
            self.assertLess(train_start, test_start)
            self.assertLess(test_start, test_end)


class TestCosts(unittest.TestCase):
    def test_higher_cost_lower_return(self):
        gross = [0.01] * 50
        turnover = [1.0] * 50
        scenarios = cost_sensitivity(gross, turnover, (0, 10, 50))
        totals = [s.total_return for s in scenarios]
        self.assertEqual(totals, sorted(totals, reverse=True))

    def test_breakeven(self):
        # sum gross = 0.5, turnover = 50 -> 0.01 per unit = 100 bps
        self.assertAlmostEqual(
            breakeven_cost_bps([0.01] * 50, [1.0] * 50), 100.0)

    def test_breakeven_no_edge(self):
        self.assertEqual(breakeven_cost_bps([-0.01] * 10, [1.0] * 10),
                         float("inf"))


class TestStability(unittest.TestCase):
    def test_smooth_peak_is_stable(self):
        def ev(p):
            return 1.0 - abs(p["window"] - 20) / 100
        res = parameter_stability(ev, {"window": 20.0})
        self.assertGreater(res.worst_ratio, 0.9)

    def test_spike_is_unstable(self):
        def ev(p):
            return 1.0 if p["window"] == 20 else 0.1
        res = parameter_stability(ev, {"window": 20.0})
        self.assertAlmostEqual(res.worst_ratio, 0.1)


if __name__ == "__main__":
    unittest.main()
