"""Step 5 - strategies. Each one only turns known data into entry/exit flags; engine.execute trades them."""
import itertools

import numpy as np

from engine import BARS_DAY, Costs, build, daily_pnl, execute

# ---- structure families (ranks are quarterly contracts; q1 = first one not yet accruing)
FAMILIES = {
    "CAL3M": {f"q{k}-q{k+1}": ((k, 1), (k + 1, -1)) for k in range(1, 12)},
    "CAL12M": {f"q{k}-q{k+4}": ((k, 1), (k + 4, -1)) for k in range(1, 9)},
    "FLY3M": {f"q{k}-{k+1}-{k+2}": ((k, 1), (k + 1, -2), (k + 2, 1)) for k in range(1, 11)},
    "FLY12M": {f"q{k}-{k+4}-{k+8}": ((k, 1), (k + 4, -2), (k + 8, 1)) for k in range(1, 5)},
    "OUTRIGHT": {f"q{k}": ((k, 1),) for k in (2, 4, 6, 8, 10, 12)},
}

GRID = [dict(look=l, entry=e, exit=x) for l, e, x in itertools.product((5, 10, 20), (1.5, 2.0, 2.5), (0.0, 0.5))]


def flags(s, kind, entry, exit, cost_side):
    """MR: fade a stretched z-score. MOM: go with it. Same grid, so the comparison is fair."""
    with np.errstate(invalid="ignore", divide="ignore"):
        dev = s.c - s.mean
        z = np.where(s.sd > 0.05, dev / s.sd, np.nan)
        if kind == "MR":
            worth = np.abs(dev) >= 2 * (2 * cost_side)    # expected move must be twice the round-trip cost
            return z < -entry, z > entry, z > -exit, z < exit, z, worth
        if kind == "MOM":
            worth = np.abs(dev) >= 2 * (2 * cost_side)
            return z > entry, z < -entry, z < exit, z > -exit, z, worth
    raise ValueError(kind)


def run_one(p, legs, kind, look, entry, exit, costs: Costs, stop_sd=2.0, first_day=0, leak=False, name=None):
    s = build(p, legs, look, name)
    cs = costs.side(s.gross)
    el, es, xl, xs, z, worth = flags(s, kind, entry, exit, cs)
    eq, held, tr = execute(s, el & worth, es & worth, xl, xs, stop_sd * s.sd, 2 * look * BARS_DAY, cs,
                           first_bar=first_day * BARS_DAY, leak=leak)
    return dict(s=s, z=z, eq=eq, held=held, trades=tr, pnl=daily_pnl(eq, p.day, len(p.days)))


def run_family(p, fam, kind, cfg, costs, first_day=0, leak=False):
    """Every structure in the family, one lot each, same parameters. No picking of winners."""
    r = {n: run_one(p, legs, kind, costs=costs, first_day=first_day, leak=leak, name=n, **cfg)
         for n, legs in FAMILIES[fam].items()}
    return r, np.sum([x["pnl"] for x in r.values()], axis=0)
