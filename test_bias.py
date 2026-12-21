"""Bias and correctness tests, run on the REAL data.   python test_bias.py

A look-ahead test that cannot fail proves nothing, so test 3 plants a leak and checks it is caught.
"""
import sys

import numpy as np
import pandas as pd

from engine import BARS_DAY, Costs, Panel, Structure, daily_pnl, execute, load_panel, split_day
from strategies import FAMILIES, run_one

CFG = dict(look=10, entry=2.0, exit=0.0)
CASES = [("CAL3M", "q4-q5", "MR"), ("CAL12M", "q2-q6", "MR"), ("FLY3M", "q3-4-5", "MR"), ("OUTRIGHT", "q6", "MOM")]
res = []


def check(name, ok, info=""):
    res.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)


def positions(p, fam, st, kind, **kw):
    return run_one(p, FAMILIES[fam][st], kind, costs=Costs(), **CFG, **kw)


if __name__ == "__main__":
    p = load_panel("SRA")
    s0, is_end = split_day(p.days)
    rng = np.random.default_rng(7)
    cuts = sorted(rng.integers(s0 + 40, len(p.days) - 5, 6).tolist() + [is_end])
    full = {c: positions(p, *c) for c in CASES}

    # 1. truncation: deleting the future must not change the past
    bad = 0
    for c in CASES:
        for d in cuts:
            r = positions(p.cut(d), *c)
            k = d * BARS_DAY
            same_last = r["s"].last_day == full[c]["s"].last_day[:k]
            j = k if same_last.all() else int(np.argmin(same_last))      # the scheduled roll flag at the cut edge
            bad += int((r["held"][:j] != full[c]["held"][:j]).sum()) + int((~np.isclose(r["eq"][:j], full[c]["eq"][:j])).sum())
            bad += int(k - j > BARS_DAY)
    check("1 truncation: positions and equity identical when the future is deleted", bad == 0, f"{len(CASES)*len(cuts)} runs, {bad} mismatches")

    # 2. perturbation: scrambling the future must not change the past, at bar level
    bad = 0
    for c in CASES:
        k = int(rng.integers(s0 * BARS_DAY + 3000, len(p.ts) - 500))
        C, O = p.C.copy(), p.O.copy()
        C[k:] += rng.normal(0, .5, C[k:].shape)
        O[k:] += rng.normal(0, .5, O[k:].shape)
        r = positions(Panel(p.ts, p.day, p.days, C, O, p.front, p.names), *c)
        bad += int((r["held"][:k] != full[c]["held"][:k]).sum())
        bad += int((~np.isclose(r["z"][:k], full[c]["z"][:k], equal_nan=True)).sum())
    check("2 perturbation: signals and positions before bar t ignore everything from t on", bad == 0, f"{bad} mismatches")

    # 3. planted leak: a z-score that peeks one bar ahead MUST be caught by the same check
    c = CASES[0]
    k = int(s0 * BARS_DAY + 9001)
    while not np.isfinite(full[c]["z"][k - 1:k + 2]).all():
        k += 1
    C = p.C.copy()
    C[k:] += rng.normal(0, .5, C[k:].shape)      # independent per contract: a parallel shift cancels in a spread
    z2 = positions(Panel(p.ts, p.day, p.days, C, p.O, p.front, p.names), *c)["z"]
    leaky_a, leaky_b = np.roll(full[c]["z"], -1), np.roll(z2, -1)
    caught = not np.isclose(leaky_a[:k], leaky_b[:k], equal_nan=True).all()
    check("3 the detector works: a planted one-bar leak is caught", caught)

    # 4. fills: strictly after the decision, at a price where every leg printed
    bad = ntr = 0
    for c in CASES:
        r = full[c]
        o, tr = r["s"].o, r["trades"]
        norm = tr[tr.why != "roll_forced"]
        bad += int((~np.isclose(o[norm.i_in], norm.px_in)).sum() + (~np.isclose(o[norm.i_out], norm.px_out)).sum())
        z = r["z"][norm.i_in.to_numpy() - 1]
        want = -np.sign(z) if c[2].startswith("MR") else np.sign(z)   # name mean-reversion styles MR...
        bad += int((want != norm.side).sum()) + int((np.abs(z) < CFG["entry"]).sum())
        ntr += len(tr)
    check("4 fills: every entry follows a signal on the PREVIOUS bar and pays a real open", bad == 0, f"{ntr} trades")

    # 5. no trade spans two contract pairs
    bad = sum(int((r["s"].seg[r["trades"].i_in] != r["s"].seg[r["trades"].i_out]).sum()) for r in full.values())
    check("5 rolls: no trade is held across a contract change", bad == 0)

    # 6. accounting: equity curve = sum of trades = sum of daily P&L
    ok = True
    for r in full.values():
        open_pnl = r["eq"][-1] - r["trades"].net.sum()
        ok &= abs(open_pnl) < 1e-6 or r["held"][-1] != 0
        ok &= abs(r["pnl"].sum() - r["eq"][-1]) < 1e-6
    check("6 accounting: equity = trades = daily P&L", bool(ok))

    # 7. hand-worked example
    n = 8
    c_ = np.array([10, 10, 8, 8.5, 9, 10, 10.5, 10.5])
    o_ = np.array([10, 10, 9, np.nan, 8.6, 9.5, 10.2, 10.5])
    st = Structure("t", ((1, 1),), c_, o_, c_, np.ones(n), np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int), 1.)
    f = np.zeros((4, n), bool)
    f[0, 2] = f[0, 3] = True          # buy signal on closes 2 and 3; bar 3 has no print, so fill is bar 4
    f[2, 5] = True                    # exit signal on close 5 -> fill bar 6
    eq, h, tr = execute(st, *f, np.full(n, 99.), 99, .3)
    exp = 10.2 - 8.6 - .6
    check("7 hand example: buy 8.60 (bar 4), sell 10.20 (bar 6), cost 0.60 -> +1.00bp",
          len(tr) == 1 and tuple(tr.loc[0, ["i_in", "i_out"]]) == (4, 6) and abs(tr.net[0] - exp) < 1e-9 and abs(eq[-1] - exp) < 1e-9)

    # 8. pure noise must not make money
    N, tot = len(p.ts), []
    for i in range(8):
        rw = 9700 + np.cumsum(np.random.default_rng(i).normal(0, .4, N))
        C = np.tile((rw / 100)[:, None], (1, len(p.names)))
        O = np.vstack([C[:1], C[:-1]])
        r = run_one(Panel(p.ts, p.day, p.days, C, O, p.front, p.names), ((4, 1),), "MR", costs=Costs(mult=0), **CFG)
        x = r["pnl"]
        tot.append(x.mean() / x.std() * np.sqrt(252))
    m, se = np.mean(tot), np.std(tot, ddof=1) / np.sqrt(len(tot))
    check("8 random walk, zero cost: mean Sharpe is indistinguishable from 0", abs(m) < 2.5 * se + 1e-9, f"mean {m:+.2f}, s.e. {se:.2f}")

    # 9. DST: 07:00 Chicago is 13:00 UTC in winter and 12:00 UTC in summer
    hr = pd.Series(p.ts[::BARS_DAY].hour, index=p.days)
    check("9 DST: session start moves 13:00 -> 12:00 UTC", set(hr["2024-01"]) == {13} and set(hr["2024-07"]) == {12})
    print(f"\n{sum(res)}/{len(res)} passed | study {p.days[s0].date()} -> {p.days[-1].date()} | OOS starts {p.days[is_end].date()}")
    sys.exit(0 if all(res) else 1)
