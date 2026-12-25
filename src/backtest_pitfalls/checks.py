"""Generic backtesting pitfall checks.

Research tool only. Not investment advice. No market prediction.
All functions operate on plain Python sequences so the package has
zero third-party dependencies.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence


# ----------------------------------------------------------------------
# 1. Look-ahead / data-leakage checks
# ----------------------------------------------------------------------
@dataclass
class LeakageReport:
    violations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations


def check_feature_timestamps(
    feature_available_at: Sequence[float],
    decision_at: Sequence[float],
) -> LeakageReport:
    """Flag decisions that use a feature before it was available.

    Both sequences use the same time unit (e.g. bar index or epoch).
    A feature used at decision time ``t`` must satisfy
    ``feature_available_at <= t``.
    """
    if len(feature_available_at) != len(decision_at):
        raise ValueError("feature_available_at and decision_at length mismatch")
    report = LeakageReport()
    for i, (avail, dec) in enumerate(zip(feature_available_at, decision_at)):
        if avail > dec:
            report.violations.append(
                f"row {i}: feature available at {avail} used for decision at {dec}"
            )
    return report


def check_execution_lag(signal_bar: Sequence[int], fill_bar: Sequence[int],
                        min_lag: int = 1) -> LeakageReport:
    """Flag fills that happen too soon after the signal bar.

    A signal computed from bar ``t``'s close cannot be filled at bar
    ``t``'s close in real trading; ``min_lag=1`` (next bar) is the
    usual minimum assumption.
    """
    if len(signal_bar) != len(fill_bar):
        raise ValueError("signal_bar and fill_bar length mismatch")
    report = LeakageReport()
    for i, (s, f) in enumerate(zip(signal_bar, fill_bar)):
        if f - s < min_lag:
            report.violations.append(
                f"trade {i}: signal bar {s}, fill bar {f}, lag {f - s} < {min_lag}"
            )
    return report


# ----------------------------------------------------------------------
# 2. In-sample / out-of-sample split evaluation
# ----------------------------------------------------------------------
@dataclass
class SplitResult:
    in_sample: float
    out_of_sample: float
    degradation: float  # out / in when in != 0, else nan


def split_evaluate(
    data: Sequence[float],
    metric: Callable[[Sequence[float]], float],
    train_fraction: float = 0.7,
) -> SplitResult:
    """Evaluate a metric on the first part vs. the held-out tail.

    Time order is preserved (no shuffling) to avoid leakage across
    the split boundary.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    cut = int(len(data) * train_fraction)
    if cut == 0 or cut == len(data):
        raise ValueError("data too short for the requested split")
    in_v = metric(data[:cut])
    out_v = metric(data[cut:])
    degradation = out_v / in_v if in_v != 0 else float("nan")
    return SplitResult(in_v, out_v, degradation)


def walk_forward_splits(n: int, n_splits: int = 4,
                        min_train_fraction: float = 0.4) -> list[tuple[int, int, int]]:
    """Expanding-window splits: list of (train_start, test_start, test_end)."""
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    first_test = int(n * min_train_fraction)
    if first_test <= 0 or first_test >= n:
        raise ValueError("n too small for walk-forward splits")
    step = (n - first_test) // n_splits
    if step == 0:
        raise ValueError("n too small for requested n_splits")
    splits = []
    for k in range(n_splits):
        test_start = first_test + k * step
        test_end = n if k == n_splits - 1 else test_start + step
        splits.append((0, test_start, test_end))
    return splits


# ----------------------------------------------------------------------
# 3. Transaction-cost / slippage sensitivity
# ----------------------------------------------------------------------
def _sharpe(returns: Sequence[float]) -> float:
    if len(returns) < 2:
        return float("nan")
    sd = statistics.pstdev(returns)
    if sd == 0:
        return float("nan")
    return statistics.fmean(returns) / sd * math.sqrt(len(returns))


@dataclass
class CostScenario:
    cost_bps: float
    total_return: float
    sharpe_like: float


def cost_sensitivity(
    gross_returns: Sequence[float],
    turnover: Sequence[float],
    cost_bps_grid: Iterable[float] = (0, 2, 5, 10, 20, 50),
) -> list[CostScenario]:
    """Recompute performance under increasing per-trade costs.

    ``turnover[i]`` is the fraction of capital traded in period ``i``
    (1.0 = full position flip). Cost drag per period is
    ``turnover * cost_bps / 10_000``.
    """
    if len(gross_returns) != len(turnover):
        raise ValueError("gross_returns and turnover length mismatch")
    scenarios = []
    for bps in cost_bps_grid:
        net = [r - t * bps / 10_000 for r, t in zip(gross_returns, turnover)]
        total = math.prod(1 + r for r in net) - 1
        scenarios.append(CostScenario(float(bps), total, _sharpe(net)))
    return scenarios


def breakeven_cost_bps(gross_returns: Sequence[float],
                       turnover: Sequence[float]) -> float:
    """Cost level (bps per unit turnover) where total return hits zero.

    Linear approximation on summed returns; returns inf if the gross
    edge is non-positive or turnover is zero.
    """
    total_turnover = sum(turnover)
    gross = sum(gross_returns)
    if total_turnover <= 0 or gross <= 0:
        return float("inf")
    return gross / total_turnover * 10_000


# ----------------------------------------------------------------------
# 4. Parameter-perturbation stability
# ----------------------------------------------------------------------
@dataclass
class StabilityResult:
    base_value: float
    neighbour_values: dict[str, float]
    worst_ratio: float   # min neighbour / base (base > 0)
    mean_ratio: float


def parameter_stability(
    evaluate: Callable[[dict], float],
    base_params: dict[str, float],
    perturbations: Iterable[float] = (-0.2, -0.1, 0.1, 0.2),
) -> StabilityResult:
    """Perturb each numeric parameter and see how fast performance decays.

    A result that only works at one exact parameter value is a classic
    overfitting symptom; neighbours should degrade gracefully.
    """
    base = evaluate(dict(base_params))
    neighbours: dict[str, float] = {}
    for name, value in base_params.items():
        for delta in perturbations:
            params = dict(base_params)
            params[name] = value * (1 + delta) if value != 0 else delta
            neighbours[f"{name}{delta:+.0%}"] = evaluate(params)
    if base > 0 and neighbours:
        ratios = [v / base for v in neighbours.values()]
        worst, mean = min(ratios), statistics.fmean(ratios)
    else:
        worst = mean = float("nan")
    return StabilityResult(base, neighbours, worst, mean)
