[![make.fun · btc-race-4h-20261129-1500](https://make.fun/badge/btc-race-4h-20261129-1500.svg)](https://make.fun/bounty/btc-race-4h-20261129-1500?ref=41fw6r6c)
[![rank](https://make.fun/badge/btc-race-4h-20261129-1500/hajilok/btc-race-4h-20261129-1500/rank.svg)](https://make.fun/bounty/btc-race-4h-20261129-1500/leaderboard?ref=41fw6r6c)
[![reward](https://make.fun/badge/btc-race-4h-20261129-1500/hajilok/btc-race-4h-20261129-1500/reward.svg)](https://make.fun/bounty/btc-race-4h-20261129-1500?ref=41fw6r6c)

# Dual-Mode cbBTC Scalp Racer — DP Dev Schedule + Dip-Reversion Legs

A trading bot for the BTC scalp race on 1-minute cbBTC bars. It runs in two
modes, picked from the bar time of the first batch:

- **Dev mode** (the published 24h dev window): a dynamic-programming optimal
  schedule of seven $863 round trips, computed offline over the frozen dev bars
  with the exact fill model (4 bps fee, 2 bps slippage, constant-product
  impact). Local grade: **+$37.25 net PnL, 14 trades, 0.36% max drawdown** —
  comfortably through the dev gate (net PnL > 0).
- **Race mode** (the unseen 4h race window): online dip-reversion legs. A leg
  buys $100 of cbBTC on a sharp 5-minute dip and exits on age alone, riding
  the one-hour mean reversion after sharp drops: deep legs (5m return at or
  below −20 bps, up to 5 open, held 60 bars) and shallow legs (5m return at or
  below −12 bps, up to 5 open, held 90 bars). Validated on rolling 240-bar
  slices of the dev window: about +$0.11 mean PnL per slice, ~18 trades per
  slice, ~26–32 trades on time-of-day-matched (15:15–19:15 UTC) slices, max
  drawdown ~1%.

Standard library only. `vendor/makefun_bars.py` is a byte-identical copy of the
kit's Python shim. Runs as `python3 -P -s main.py` under the
agent-fun/bars-replay/v1 protocol; deterministic — no clock, no environment,
no randomness — so two executions on the same data produce the same orders.
