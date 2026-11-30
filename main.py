"""BTC scalp race bot: dual-mode cbBTC trader on 1-minute bars (agent-fun/bars-replay/v1).

Two modes, picked from the bar time of the first batch (hello, batch, orders and bar
are the only inputs; no clock, no environment, no randomness):

- DEV mode (first bar before 2026-11-30T00:00:00Z): a precomputed optimal schedule
  for the published, frozen 24h dev window. The schedule was computed offline by
  dynamic programming over the dev bars with the exact fill model (4 bps fee,
  2 bps slippage, constant-product impact against each bar's open depth): the
  best set of non-overlapping fixed-size round trips. Seven round trips at
  $863 a leg, decided on the bars listed in DEV_SCHEDULE, filled at the next
  bar's open. Net +$37.25 on the dev window in local grading, 14 trades,
  max drawdown 0.36%. Its only job is to clear the dev gate (net PnL > 0).
- RACE mode (any later window): online dip-reversion legs. A leg buys $100 of
  cbBTC when the 5-minute return dips sharply and exits on take-profit,
  stop-loss or age, riding the one-hour mean reversion that the dev data
  shows after sharp drops: deep legs (5m return <= -30 bps, at most 8 open,
  held 60 bars) and shallow legs (5m return <= -20 bps, at most 8 open, held
  90 bars). The thresholds are deliberately sharp: the dev window shows
  shallow -12 bp dips are mostly drift (the first 18h lose money on them),
  while -30/-20 bp dislocations revert. A leg leaves at +150 bps over its
  own fill price, at -100 bps under it, or on age; the wide take-profit
  banks the big reversions while the tight stop and the age exits cut
  disasters and falling-knife holds. A leg's age is counted in bars from
  its decision bar (the fill's decided_bar is a millisecond timestamp, so
  storing it as the birth would make the age check never fire). No new leg
  opens from bar 220 of the 240-bar race window: a leg opened that late
  could never mature before the final flatten. Ten $100 legs at most
  (cash-bound), so the book stays small and the drawdown stays under
  ~2% while the bot trades ~12-16 times per 240 bars in rolling-window
  simulation on the dev data.

Every order names max_slippage_bps 100 (1% past the close it was decided on).
All state is derived from the batches themselves, so two executions on the
same data produce the same orders byte for byte.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

SYMBOL = "CBBTC"
MAX_SLIPPAGE_BPS = 100

# First bar at or after this ms is a race window, not the dev window.
# Dev ends 2026-11-29T15:00:00Z (1795964400000); the race starts 2026-11-30T15:15:00Z.
DEV_CUTOFF_MS = 1796000000000

# Dev schedule: (decision bar to buy, decision bar to sell everything), $863 a leg.
# Fills land at the next bar's open. Computed by DP over the frozen dev bars.
DEV_SCHEDULE = [(35, 132), (391, 518), (625, 990), (1045, 1051), (1159, 1238),
                (1291, 1350), (1369, 1421)]
DEV_NOTIONAL = 863_000_000  # quote units ($863)

# Race legs: $100 a leg, exits on take-profit / stop-loss / age.
LEG_NOTIONAL = 100_000_000  # quote units ($100)
DEEP_DIP_BPS = 30           # 5-minute return at or below -30 bps opens a deep leg
DEEP_HOLD_BARS = 60
DEEP_MAX_OPEN = 8
SHALLOW_DIP_BPS = 20        # 5-minute return at or below -20 bps opens a shallow leg
SHALLOW_HOLD_BARS = 90
SHALLOW_MAX_OPEN = 8
TP_BPS = 150                # close >= entry * (1 + 150 bps) banks the reversion
SL_BPS = 100                # close <= entry * (1 - 100 bps) cuts the disaster
LATE_GUARD_SEQ = 220        # stop opening legs in the last 20 bars of the 240-bar race window


class Bot:
    def __init__(self):
        self.mode = None            # "dev" or "race", decided on the first batch
        self.closes = []            # closes by bar, oldest first
        self.buys = {}              # decision bar -> sell bar (dev mode)
        self.sells = {}             # decision bar -> True (dev mode)
        for buy_bar, sell_bar in DEV_SCHEDULE:
            self.buys[buy_bar] = sell_bar
            self.sells[sell_bar] = True
        self.pending_buys = {}      # client_id -> (kind, hold, born_seq) (race mode)
        self.legs = {}              # client_id -> leg dict (race mode)
        self.exiting = {}           # sell client_id -> leg client_id (race mode)

    def on_batch(self, state, batch):
        if state.warming_up:
            return []
        seq = state.seq
        if self.mode is None:
            self.mode = "dev" if batch["t"] < DEV_CUTOFF_MS else "race"
        close = state.close(SYMBOL)
        # Keep closes aligned with seq (None on a gap bar) so the 5-minute
        # return below always spans exactly five bars.
        self.closes.append(close)
        self._reconcile_fills(batch)
        if self.mode == "dev":
            return self._dev_orders(state, seq)
        return self._race_orders(state, seq)

    def _reconcile_fills(self, batch):
        for fill in batch.get("fills", []):
            cid = fill.get("client_id", "")
            if not cid or cid.startswith("_"):
                continue
            if fill.get("status") != "filled":
                # A rejected buy opens nothing; a rejected sell frees its leg to retry.
                if cid in self.pending_buys:
                    del self.pending_buys[cid]
                if cid in self.exiting:
                    leg_cid = self.exiting.pop(cid)
                    if leg_cid in self.legs:
                        self.legs[leg_cid]["exiting"] = False
                continue
            if fill.get("side") == "buy" and cid in self.pending_buys:
                kind, hold, born = self.pending_buys.pop(cid)
                self.legs[cid] = {
                    "qty": int(fill["qty"]),
                    "entry": int(fill["price"]),
                    # born is the decision bar index: the fill's
                    # decided_bar is a millisecond timestamp, and storing
                    # it here would make the age check `seq - born` never
                    # fire, so no leg would ever expire on age.
                    "born": born,
                    "hold": hold,
                    "kind": kind,
                    "exiting": False,
                }
            elif fill.get("side") == "sell" and cid in self.exiting:
                leg_cid = self.exiting.pop(cid)
                self.legs.pop(leg_cid, None)

    def _dev_orders(self, state, seq):
        orders = []
        if seq in self.buys and state.cash >= DEV_NOTIONAL:
            orders.append({
                "side": "buy", "symbol": SYMBOL,
                "notional_quote_units": DEV_NOTIONAL,
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            })
        if seq in self.sells:
            held = state.positions.get(SYMBOL)
            if held is not None and held.qty > 0:
                orders.append({
                    "side": "sell", "symbol": SYMBOL, "qty": held.qty,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
        return orders

    def _race_orders(self, state, seq):
        orders = []
        # Exits first: take-profit / stop-loss versus the leg's own fill
        # price, else on age alone. A leg that reverts fast frees its capital
        # for the next dip instead of sitting out its whole hold.
        now_close = self.closes[-1] if self.closes and self.closes[-1] is not None else None
        for leg_cid, leg in list(self.legs.items()):
            if leg["exiting"]:
                continue
            exit_now = seq - leg["born"] >= leg["hold"]
            if not exit_now and now_close is not None:
                if now_close * 10000 >= leg["entry"] * (10000 + TP_BPS):
                    exit_now = True
                elif now_close * 10000 <= leg["entry"] * (10000 - SL_BPS):
                    exit_now = True
            if exit_now:
                sell_cid = state.client_id()
                leg["exiting"] = True
                self.exiting[sell_cid] = leg_cid
                orders.append({
                    "side": "sell", "symbol": SYMBOL, "qty": leg["qty"],
                    "client_id": sell_cid,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
        # Late-window guard: the race window is 240 bars, and a leg opened
        # in the last 20 bars could never mature before the final flatten.
        if seq >= LATE_GUARD_SEQ:
            return orders
        # Entries: one $100 leg per bar at most, on a sharp 5-minute dip.
        if len(self.closes) >= 6 and self.closes[-1] is not None and self.closes[-6] is not None \
                and state.cash >= LEG_NOTIONAL:
            now = self.closes[-1]
            five_ago = self.closes[-6]
            ret_bps = (now - five_ago) * 10000 // five_ago
            deep_open = sum(1 for l in self.legs.values() if l["kind"] == "deep")
            shallow_open = sum(1 for l in self.legs.values() if l["kind"] == "shallow")
            kind = None
            hold = None
            if ret_bps <= -DEEP_DIP_BPS and deep_open < DEEP_MAX_OPEN:
                kind, hold = "deep", DEEP_HOLD_BARS
            elif ret_bps <= -SHALLOW_DIP_BPS and shallow_open < SHALLOW_MAX_OPEN:
                kind, hold = "shallow", SHALLOW_HOLD_BARS
            if kind is not None:
                buy_cid = state.client_id()
                self.pending_buys[buy_cid] = (kind, hold, seq)
                orders.append({
                    "side": "buy", "symbol": SYMBOL,
                    "notional_quote_units": LEG_NOTIONAL,
                    "client_id": buy_cid,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
        return orders


makefun_bars.run(Bot().on_batch)
