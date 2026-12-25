"""Synthetic-data demo. No real market data, no real strategy.

Run:  PYTHONPATH=src python3 examples/demo.py
"""
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from backtest_pitfalls import (  # noqa: E402
    breakeven_cost_bps,
    check_execution_lag,
    check_feature_timestamps,
    cost_sensitivity,
    parameter_stability,
    split_evaluate,
)

rng = random.Random(42)  # fixed seed: fully reproducible synthetic data
N = 500
# Synthetic per-period gross returns of a fictional rule.
gross = [rng.gauss(0.0005, 0.01) for _ in range(N)]
turnover = [rng.choice([0.0, 0.5, 1.0]) for _ in range(N)]

print("== 1. Look-ahead checks ==")
# Feature computed from bar t close, decision also at bar t -> leak.
leaky = check_feature_timestamps([i + 1 for i in range(5)], list(range(5)))
print("leaky feature violations:", len(leaky.violations))
clean = check_feature_timestamps(list(range(5)), [i + 1 for i in range(5)])
print("clean feature ok:", clean.ok)
fills = check_execution_lag([10, 20, 30], [10, 21, 32])
print("same-bar fill violations:", fills.violations)

print("\n== 2. In-sample vs out-of-sample ==")
res = split_evaluate(gross, lambda xs: statistics.fmean(xs))
print(f"in={res.in_sample:.5f} out={res.out_of_sample:.5f} "
      f"degradation={res.degradation:.2f}")

print("\n== 3. Cost sensitivity ==")
for s in cost_sensitivity(gross, turnover):
    print(f"cost {s.cost_bps:>4.0f} bps  total {s.total_return:+.2%}  "
          f"sharpe-like {s.sharpe_like:.2f}")
print(f"breakeven cost ≈ {breakeven_cost_bps(gross, turnover):.1f} bps")

print("\n== 4. Parameter perturbation stability ==")
# Fictional evaluator: performance peaks near window=20, decays smoothly.
def evaluate(p):
    return 1.0 - abs(p["window"] - 20) / 100 - abs(p["threshold"] - 1.0) / 10

stab = parameter_stability(evaluate, {"window": 20.0, "threshold": 1.0})
print(f"base={stab.base_value:.3f} worst neighbour ratio={stab.worst_ratio:.2f} "
      f"mean ratio={stab.mean_ratio:.2f}")
print("\nDemo only — synthetic data, not investment advice.")
