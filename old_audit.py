"""Audit of the original notebook: how much of its P&L was made on bars nobody could trade?

Re-runs the notebook's cell-4 logic unchanged (same z-score, thresholds, stop, cost) on the same
continuation files, then splits every trade's P&L into (a) bars where a leg changed contract and
(b) genuine same-contract price moves.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import OUT, RAW_PQ

TICK = 0.005
TH = {0: (-2.0, 2.0, .2, 0.), 1: (-2.5, 2.5, .2, 0.), 2: (-3., 3., .2, 0.)}


def load(i):
    d = pd.read_parquet(RAW_PQ / f"SRA_{i}.parquet", columns=["ts", "contract", "close"])
    loc = d.ts.dt.tz_convert("US/Central")
    d = d[(loc.dt.dayofweek < 5) & (loc.dt.hour != 16)]           # the notebook's own filters
    return d.assign(contract=d.contract.astype(str), close=d.close.astype("float64").round(4)).set_index("ts")


def run(pair):
    a, b = pair
    x = load(a).join(load(b), how="inner", lsuffix="1", rsuffix="2")
    p = x.close1 - x.close2
    roll = ((x.contract1 != x.contract1.shift()) | (x.contract2 != x.contract2.shift())).values
    ema, sd = p.ewm(span=250, adjust=False).mean(), p.rolling(250).std()
    z = ((p - ema) / sd).fillna(0).where(~(sd < 2 * TICK), 0).values
    rk = p.rolling(54).std().rolling(270).rank(pct=True).fillna(.5).values
    reg = np.where(rk < .4, 0, np.where(rk > .85, 2, 1))
    p = p.values
    pos, ep, tot, roll_pnl, n, wins, cur, span = 0, 0., 0., 0., 0, 0, 0., 0
    for i in range(1, len(p)):
        el, es, xl, xs = TH[reg[i - 1]]
        if pos:
            d = pos * (p[i] - p[i - 1]) / TICK
            cur += d
            if roll[i]:
                roll_pnl += d
                span += 1
            stop = pos * (p[i] - ep) / TICK <= -20
            if stop or (pos == 1 and z[i - 1] > xl) or (pos == -1 and z[i - 1] < xs):
                tot += cur - 1
                wins += cur - 1 > 0
                n += 1
                pos = 0
        if pos == 0:
            if z[i - 1] < el:
                pos, ep, cur = 1, p[i], 0.
            elif z[i - 1] > es:
                pos, ep, cur = -1, p[i], 0.
    pairs = x.contract1.str[-3:] + x.contract2.str[-3:]
    return dict(structure=f"Cal_SRA_{a}_{b}", trades=n, net_ticks=round(tot, 1), roll_ticks=round(roll_pnl, 1),
                net_ex_roll=round(tot - roll_pnl, 1), rolls_held_through=span, contract_pairs=int(pairs.nunique()))


if __name__ == "__main__":
    jobs = [(i, i + g) for g in (1, 2, 3) for i in range(5, 15 - g)]
    with ProcessPoolExecutor(3) as ex:
        r = pd.DataFrame(ex.map(run, jobs))
    r.to_csv(OUT / "old_notebook_audit.csv", index=False)
    print(r.to_string(index=False))
    print("TOTAL", r[["trades", "net_ticks", "roll_ticks", "net_ex_roll", "rolls_held_through"]].sum().to_dict())
