"""Step 6 - research run. Parameters are chosen on a panel that physically ends at the IS boundary;
the out-of-sample 25% is then scored once with the choice frozen.

    python research.py
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import OUT
from engine import Costs, deflated_sharpe, load_panel, sharpe, split_day, summary
from strategies import FAMILIES, GRID, run_family

JOBS = [(f, k) for f in FAMILIES for k in ("MR", "MOM")]


def tr_all(r, lo, hi):
    x = pd.concat([v["trades"].assign(structure=n) for n, v in r.items()], ignore_index=True)
    return x[(x.i_in // 48 >= lo) & (x.i_in // 48 < hi)]


def work(job):
    fam, kind = job
    p = load_panel("SRA")
    s0, s1 = split_day(p.days)
    ins = p.cut(s1)                                    # OOS does not exist for anything in this block
    grid = []
    for g in GRID:
        r, pnl = run_family(ins, fam, kind, g, Costs(), first_day=s0)
        grid.append(dict(family=fam, kind=kind, **g, **summary(pnl[s0:], tr_all(r, s0, s1))))
    grid = pd.DataFrame(grid)
    best = GRID[int(grid.sharpe.idxmax())]
    # ---- frozen. Score the full period once.
    N = len(p.days)
    r, pnl = run_family(p, fam, kind, best, Costs(), first_day=s0)
    out = dict(family=fam, kind=kind, **best)
    out["is"] = summary(pnl[s0:s1], tr_all(r, s0, s1))
    out["oos"] = summary(pnl[s1:], tr_all(r, s1, N))
    # diagnostics on the frozen choice
    sens = {}
    for nm, c in {"0x": Costs(mult=0), "0.5x": Costs(mult=.5), "2x": Costs(mult=2), "legged": Costs(legged=True)}.items():
        _, q = run_family(p, fam, kind, best, c, first_day=s0)
        sens[nm] = [round(sharpe(q[s0:s1]), 2), round(sharpe(q[s1:]), 2)]
    _, q = run_family(p, fam, kind, best, Costs(), first_day=s0, leak=True)
    out["cost_sens"], out["leak"] = sens, [round(sharpe(q[s0:s1]), 2), round(sharpe(q[s1:]), 2)]
    tr = tr_all(r, s0, N).assign(family=fam, kind=kind)
    return grid, out, pd.Series(pnl[s0:], index=p.days[s0:], name=f"{fam}_{kind}"), tr


if __name__ == "__main__":
    t0 = time.time()
    p = load_panel("SRA")                              # builds the cache once, before the workers start
    s0, s1 = split_day(p.days)
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(work, JOBS))
    grid = pd.concat([r[0] for r in res], ignore_index=True)
    pnl = pd.concat([r[2] for r in res], axis=1)
    trades = pd.concat([r[3] for r in res], ignore_index=True)
    trades["t_in"], trades["t_out"] = p.ts[trades.i_in], p.ts[trades.i_out]
    best = [r[1] for r in res]
    for b in best:                                     # deflate by EVERY configuration tried, all families
        x = pnl[f"{b['family']}_{b['kind']}"].iloc[: s1 - s0].to_numpy()
        b["dsr_is"] = round(deflated_sharpe(x, len(grid)), 3)
    grid.to_csv(OUT / "grid_is.csv", index=False)
    pnl.to_parquet(OUT / "pnl.parquet")
    trades.to_parquet(OUT / "trades.parquet")
    json.dump(dict(start=str(p.days[s0].date()), oos=str(p.days[s1].date()), end=str(p.days[-1].date()),
                   n_is=s1 - s0, n_oos=len(p.days) - s1, n_trials=len(grid), best=best),
              open(OUT / "research.json", "w"), indent=1)
    show = pd.DataFrame([dict(strat=f"{b['family']} {b['kind']}", cfg=f"{b['look']}d/{b['entry']}/{b['exit']}",
                              IS_bp=b["is"]["net_bp"], IS_SR=b["is"]["sharpe"], IS_t=b["is"]["t_stat"], DSR=b["dsr_is"],
                              IS_n=b["is"]["trades"], OOS_bp=b["oos"]["net_bp"], OOS_SR=b["oos"]["sharpe"],
                              OOS_t=b["oos"]["t_stat"], OOS_n=b["oos"]["trades"], OOS_win=b["oos"]["win_pct"],
                              OOS_dd=b["oos"]["max_dd_bp"], c0=b["cost_sens"]["0x"], c2=b["cost_sens"]["2x"],
                              legged=b["cost_sens"]["legged"], leak=b["leak"]) for b in best])
    print(show.to_string(index=False))
    g = grid.groupby(["family", "kind"]).sharpe.agg(["min", "median", "max", lambda x: (x > 0).mean()])
    print(g.round(2).to_string())
    print("sec", round(time.time() - t0, 1))
