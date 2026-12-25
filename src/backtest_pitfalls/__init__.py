"""Backtesting Pitfalls — generic research checks.

Not investment advice. Does not predict markets or provide signals.
"""
from .checks import (
    CostScenario,
    LeakageReport,
    SplitResult,
    StabilityResult,
    breakeven_cost_bps,
    check_execution_lag,
    check_feature_timestamps,
    cost_sensitivity,
    parameter_stability,
    split_evaluate,
    walk_forward_splits,
)

__version__ = "0.1.0"
__all__ = [
    "CostScenario",
    "LeakageReport",
    "SplitResult",
    "StabilityResult",
    "breakeven_cost_bps",
    "check_execution_lag",
    "check_feature_timestamps",
    "cost_sensitivity",
    "parameter_stability",
    "split_evaluate",
    "walk_forward_splits",
]
