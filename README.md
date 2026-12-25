# Backtesting Pitfalls

Small, dependency-free Python checks for the most common ways a backtest
lies to you. Built for research hygiene — **not investment advice, no
market prediction, no trading signals.**

> Historical simulation does not represent future results. This tool
> checks methodology, not profitability.

## What it checks

1. **Look-ahead / data leakage** — was every feature actually available
   at decision time? Was the fill assumed at a bar you could not have
   traded?
2. **In-sample vs out-of-sample degradation** — time-ordered split and
   expanding-window walk-forward splits, no shuffling.
3. **Cost & slippage sensitivity** — performance across a grid of
   per-trade costs, plus the breakeven cost level where the edge dies.
4. **Parameter-perturbation stability** — nudge each parameter ±10–20%
   and watch whether performance decays gracefully or falls off a cliff
   (a classic overfitting symptom).

## Quick start

```bash
PYTHONPATH=src python3 examples/demo.py      # synthetic-data demo
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

```python
from backtest_pitfalls import check_execution_lag, cost_sensitivity

report = check_execution_lag(signal_bar=[10, 20], fill_bar=[10, 21])
print(report.violations)  # same-bar fill flagged

for s in cost_sensitivity(gross_returns, turnover):
    print(s.cost_bps, s.total_return)
```

## Design notes

- Zero third-party dependencies; plain sequences in, dataclasses out.
- All examples use **synthetic data with a fixed seed** — no real market
  data, no real strategy, fully reproducible.
- Generic methodology only. Bring your own strategy; this package will
  happily tell you why its backtest might be too good to be true.

## 中文简介

回测避坑通用检查工具：未来函数/数据泄漏、样本内样本外衰减、成本滑点
敏感性、参数扰动稳定性。研究工具，非投资建议，不预测涨跌，不提供信号。
演示全部使用合成数据。

## License

MIT. Developed with AI assistance; methodology reviewed by a human.

## Need a full audit?
I offer independent backtest audits (lookahead, costs, out-of-sample, parameter stability) as a service:
https://www.fiverr.com/yuming_data/audit-your-trading-strategy-backtest-for-bias-and-leakage
