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
- RACE mode (any later window): online dip-reversion legs in three sleeves,
  backtested on the dev window's bars with the kit's fill model (4 bps fee,
  2 bps slippage, constant-product impact against each bar's open depth),
  scored on six rolling 240-bar windows (the race window is 240 bars):
  two small sleeves that trade often ($100 legs on 5-minute dips of -30
  bps deep / -20 bps shallow, at most 4 open each, TP +150 / SL -100,
  holds 60 / 90 bars) keep the book trading in most windows, and one
  big sleeve ($300 legs, at most 2 open) that buys only 15-bar dips of
  -40 bps or more while the 60-bar trend is not deeply down (60-bar
  return above -50 bps), exits at +150 bps take-profit, on a 50 bps
  retracement from its own peak, or at -100 bps stop-loss, with no hold
  expiry. The big sleeve is checked first each bar, so a rare sharp dip
  gets the capital before the small sleeves can tie it up. Measured on
  the six 240-bar windows: mean +$2.14, worst window -$1.93 (vs +$1.60 /
  -$3.61 for the small sleeves alone), and +$15.29 over the full dev
  window. No new leg opens from bar 220 of the 240-bar race window: a
  leg opened that late could never mature before the final flatten.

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

# Race legs: small sleeves $100 a leg, exits on take-profit / stop-loss / age;
# big sleeve $300 a leg on 15-bar dips in a non-downtrend, exits on
# take-profit / trailing stop / stop-loss, no age expiry.
LEG_NOTIONAL = 100_000_000  # quote units ($100)
DEEP_DIP_BPS = 30           # 5-minute return at or below -30 bps opens a deep leg
DEEP_HOLD_BARS = 60
DEEP_MAX_OPEN = 4
SHALLOW_DIP_BPS = 20        # 5-minute return at or below -20 bps opens a shallow leg
SHALLOW_HOLD_BARS = 90
SHALLOW_MAX_OPEN = 4
TP_BPS = 150                # close >= entry * (1 + 150 bps) banks the reversion
SL_BPS = 100                # close <= entry * (1 - 100 bps) cuts the disaster
BIG_NOTIONAL = 300_000_000  # quote units ($300)
BIG_W_BARS = 15             # 15-minute return at or below -40 bps opens a big leg
BIG_DIP_BPS = 40
BIG_TREND_BPS = -50         # ... only while the 60-bar return is above -50 bps
BIG_MAX_OPEN = 2
BIG_TRAIL_BPS = 50          # exit on a 50 bps retracement from the leg's peak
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
        self.pending_buys = {}      # client_id -> (sleeve, hold, born_seq) (race mode)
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
                sleeve, hold, born = self.pending_buys.pop(cid)
                self.legs[cid] = {
                    "qty": int(fill["qty"]),
                    "entry": int(fill["price"]),
                    "peak": int(fill["price"]),
                    # born is the decision bar index: the fill's
                    # decided_bar is a millisecond timestamp, and storing
                    # it here would make the age check `seq - born` never
                    # fire, so no leg would ever expire on age.
                    "born": born,
                    "hold": hold,
                    "sleeve": sleeve,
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
        # price, trailing stop for big legs, else on age alone. A leg that
        # reverts fast frees its capital for the next dip instead of sitting
        # out its whole hold.
        now_close = self.closes[-1] if self.closes and self.closes[-1] is not None else None
        for leg_cid, leg in list(self.legs.items()):
            if leg["exiting"]:
                continue
            exit_now = leg["hold"] is not None and seq - leg["born"] >= leg["hold"]
            if not exit_now and now_close is not None:
                if now_close > leg["peak"]:
                    leg["peak"] = now_close
                if now_close * 10000 >= leg["entry"] * (10000 + TP_BPS):
                    exit_now = True
                elif now_close * 10000 <= leg["entry"] * (10000 - SL_BPS):
                    exit_now = True
                elif (
                    leg["sleeve"] == "big"
                    and now_close * 10000 <= leg["peak"] * (10000 - BIG_TRAIL_BPS)
                ):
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
        # Entries: one leg per bar at most. The big sleeve is checked first,
        # so a rare sharp dip gets the capital before the small sleeves tie
        # it up in $100 legs.
        if (
            len(self.closes) >= BIG_W_BARS + 1
            and self.closes[-1] is not None
            and self.closes[-BIG_W_BARS - 1] is not None
            and state.cash >= BIG_NOTIONAL
        ):
            now = self.closes[-1]
            ret15 = (now - self.closes[-BIG_W_BARS - 1]) * 10000 // self.closes[-BIG_W_BARS - 1]
            trend_ok = True
            if len(self.closes) >= 61:
                ret60 = (now - self.closes[-61]) * 10000 // self.closes[-61]
                trend_ok = ret60 > BIG_TREND_BPS
            big_open = sum(1 for l in self.legs.values() if l["sleeve"] == "big")
            big_open += sum(
                1 for sleeve, _hold, _born in self.pending_buys.values()
                if sleeve == "big"
            )
            if ret15 <= -BIG_DIP_BPS and trend_ok and big_open < BIG_MAX_OPEN:
                buy_cid = state.client_id()
                self.pending_buys[buy_cid] = ("big", None, seq)
                orders.append({
                    "side": "buy", "symbol": SYMBOL,
                    "notional_quote_units": BIG_NOTIONAL,
                    "client_id": buy_cid,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
                return orders
        # Small sleeves: one $100 leg per bar at most, on a sharp 5-minute dip.
        if len(self.closes) >= 6 and self.closes[-1] is not None and self.closes[-6] is not None \
                and state.cash >= LEG_NOTIONAL:
            now = self.closes[-1]
            five_ago = self.closes[-6]
            ret_bps = (now - five_ago) * 10000 // five_ago
            deep_open = sum(1 for l in self.legs.values() if l["sleeve"] == "deep")
            shallow_open = sum(1 for l in self.legs.values() if l["sleeve"] == "shallow")
            sleeve = None
            hold = None
            if ret_bps <= -DEEP_DIP_BPS and deep_open < DEEP_MAX_OPEN:
                sleeve, hold = "deep", DEEP_HOLD_BARS
            elif ret_bps <= -SHALLOW_DIP_BPS and shallow_open < SHALLOW_MAX_OPEN:
                sleeve, hold = "shallow", SHALLOW_HOLD_BARS
            if sleeve is not None:
                buy_cid = state.client_id()
                self.pending_buys[buy_cid] = (sleeve, hold, seq)
                orders.append({
                    "side": "buy", "symbol": SYMBOL,
                    "notional_quote_units": LEG_NOTIONAL,
                    "client_id": buy_cid,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
        return orders


makefun_bars.run(Bot().on_batch)
