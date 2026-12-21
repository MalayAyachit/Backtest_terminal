"""Step 4 - the core engine: panel, structures, execution loop, metrics.

Timing contract (what makes it look-ahead free)
  * A bar stamped 10:00 covers 10:00-10:10 and is KNOWN at 10:10.
  * Decisions use bars up to and including t. Orders fill at the OPEN of the first later bar in which
    EVERY leg really traded. A stop seen on the close of t is also filled on a later open, never on t.
  * z-scores for a spread use the history of that exact pair of contracts, never a stitched series.
  * Contracts roll on a date fixed in advance by the calendar. P&L can only accrue on one contract pair.

Units: P&L in basis points of price (0.01) per 1-lot structure. 1bp on one SR3 contract = USD 25.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from clean import bday
from config import CLEAN, IS_FRACTION

BARS_DAY = 48                         # 07:00-15:00 Chicago
WARMUP, START, END = "2021-10-01", "2022-01-03", "2026-05-22"
ROLL_BD = 5                           # leave a contract 5 business days before its rate period starts
STALE = 6                             # a print is usable as a mark for at most 6 bars, same day only
MAX_RANK = 12


# ------------------------------------------------------------------ panel
@dataclass
class Panel:
    ts: pd.DatetimeIndex
    day: np.ndarray                   # integer day number per bar
    days: pd.DatetimeIndex            # trading dates
    C: np.ndarray                     # last known close, bars x contracts (stale-limited)
    O: np.ndarray                     # open, NaN when the contract did not trade in the bar
    front: np.ndarray                 # per day: column of rank 1
    names: list
    prod: str = "SRA"

    def cols(self, d, legs):
        """Matrix columns of the contracts that hold these ranks on day d."""
        return [self.front[d] + r - 1 for r, _ in legs]

    def cut(self, n_days):
        """The same panel as it looked at the end of day n_days (used for IS runs and leak tests)."""
        k = int(np.searchsorted(self.day, n_days))
        return Panel(self.ts[:k], self.day[:k], self.days[:n_days], self.C[:k], self.O[:k],
                     self.front[:n_days], self.names, self.prod)


def us_grid():
    d = pd.read_parquet(CLEAN / "SRA.parquet", columns=["td"]).td.unique()
    d = pd.DatetimeIndex(sorted(d))
    d = d[(d >= WARMUP) & (d <= END)]
    base = (d + pd.Timedelta(hours=7)).tz_localize("America/Chicago")
    ts = pd.DatetimeIndex(np.add.outer(base.tz_convert("UTC").as_unit("ns").asi8,
                                       np.arange(BARS_DAY) * 600 * 10**9).ravel(), tz="UTC")
    return d, ts


def load_panel(prod="SRA"):
    cache = CLEAN / f"{prod}_panel.npz"
    src = CLEAN / f"{prod}.parquet"
    cd = pd.read_parquet(CLEAN / f"{prod}_contracts.parquet")
    days, ts = us_grid()
    names = list(cd.index)
    if cache.exists() and cache.stat().st_mtime > src.stat().st_mtime:
        z = np.load(cache)
        C, O = z["C"], z["O"]
    else:
        x = pd.read_parquet(src, columns=["contract", "ts", "open", "close"])
        x["ts"] = x.ts.dt.as_unit("ns")
        x = x[(x.ts >= ts[0]) & (x.ts <= ts[-1])]
        r = ts.get_indexer(x.ts)
        k = x.contract.astype(str).map({c: i for i, c in enumerate(names)}).to_numpy()
        ok = r >= 0
        O = np.full((len(ts), len(names)), np.nan)
        C = O.copy()
        O[r[ok], k[ok]] = np.round(x.open.to_numpy("float64")[ok], 4)
        C[r[ok], k[ok]] = np.round(x.close.to_numpy("float64")[ok], 4)
        # forward-fill within the day, at most STALE bars
        C3 = C.reshape(len(days), BARS_DAY, -1)
        age = np.zeros((len(days), len(names)))
        for b in range(1, BARS_DAY):
            miss = np.isnan(C3[:, b])
            age = np.where(miss, age + 1, 0)
            C3[:, b] = np.where(miss & (age <= STALE), C3[:, b - 1], C3[:, b])
        C = C3.reshape(len(ts), -1)
        np.savez_compressed(cache, C=C, O=O)
    key = pd.to_datetime(cd["start"])
    rolls = pd.DatetimeIndex([d - bday(prod, ROLL_BD) for d in key])
    front = np.searchsorted(rolls.values, days.values, side="right")
    return Panel(ts, np.repeat(np.arange(len(days)), BARS_DAY), days, C, O, front, names, prod)


def split_day(days):
    """First out-of-sample day number: 75% of the STUDY days (warm-up excluded)."""
    s = int(np.searchsorted(days.values, np.datetime64(START)))
    return s, s + int(round((len(days) - s) * IS_FRACTION))


# ------------------------------------------------------------------ structures
@dataclass
class Structure:
    name: str
    legs: tuple                       # ((rank, weight), ...)
    c: np.ndarray                     # mark, bp
    o: np.ndarray                     # executable open, bp (NaN unless every leg traded)
    mean: np.ndarray
    sd: np.ndarray
    last_day: np.ndarray              # final day before a scheduled roll: exits only
    seg: np.ndarray                   # contract-pair id
    day: np.ndarray
    gross: float = 0.0                # sum |weights| = number of contracts per 1-lot structure


def rolling_stats(s, win, minp):
    r = pd.Series(s).rolling(win, min_periods=minp)
    return r.mean().to_numpy(), r.std().to_numpy()


def build(p: Panel, legs, look_days, name=None):
    n = len(p.ts)
    c, o, mu, sd = (np.full(n, np.nan) for _ in range(4))
    last = np.zeros(n, bool)
    win = look_days * BARS_DAY
    fr = p.front
    edges = [0] + (np.flatnonzero(np.diff(fr)) + 1).tolist() + [len(fr)]
    # when a sample is cut inside a segment the roll is still scheduled, but not yet: no early exit
    for a, b in zip(edges[:-1], edges[1:]):
        cols = p.cols(a, legs)
        if max(cols) >= p.C.shape[1]:
            continue
        w = np.array([x for _, x in legs], float) * 100
        i0, i1 = a * BARS_DAY, min(b * BARS_DAY, n)
        h0 = max(0, i0 - win)
        s = p.C[h0:i1][:, cols] @ w                       # this exact pair's own past
        m, d = rolling_stats(s, win, int(win * .6))
        c[i0:i1], mu[i0:i1], sd[i0:i1] = s[i0 - h0:], m[i0 - h0:], d[i0 - h0:]
        o[i0:i1] = p.O[i0:i1][:, cols] @ w
        if b < len(fr):
            last[(b - 1) * BARS_DAY:i1] = True
    return Structure(name or "+".join(f"{x:+g}q{r}" for r, x in legs), tuple(legs), c, o, mu, sd, last,
                     np.repeat(fr, BARS_DAY)[:n], p.day, float(sum(abs(x) for _, x in legs)))


# ------------------------------------------------------------------ costs
@dataclass
class Costs:
    half_spread_bp: float = 0.25      # half of the 0.5bp tick, crossed on the way in AND out
    commission_bp: float = 0.05       # USD 1.25 per contract per side = 0.05bp
    legged: bool = False              # False: listed calendar/fly, one spread to cross. True: every leg
    mult: float = 1.0

    def side(self, gross):
        return self.mult * (self.half_spread_bp * (gross if self.legged else 1) + self.commission_bp * gross)


# ------------------------------------------------------------------ execution loop
def execute(s: Structure, el, es, xl, xs, stop, max_hold, cost_side, first_bar=0, leak=False):
    """Event loop. el/es/xl/xs: entry/exit conditions known at the close of each bar.

    `leak=True` fills on the SAME close that produced the signal. It exists only so the bias can be
    measured; nothing in the project trades on it.
    """
    n = len(s.c)
    c, o = s.c.tolist(), (s.c if leak else s.o).tolist()
    el, es, xl, xs = (np.asarray(a, bool).tolist() for a in (el, es, xl, xs))
    stp, last, seg = np.asarray(stop, float).tolist(), s.last_day.tolist(), s.seg.tolist()
    eq, held = np.zeros(n), np.zeros(n, np.int8)
    cash = 0.0
    pos = want = side = 0
    mark = 0.0
    ep = et = st0 = None
    lock, why = 0, ""
    trades = []
    for t in range(n):
        if leak:
            pass
        elif want != pos and o[t] == o[t]:
            px = o[t]
            if want:                                   # open
                pos, ep, et, st0 = want, px, t, stp[t - 1]
                cash -= pos * px + cost_side
            else:                                      # close
                cash += pos * px - cost_side
                trades.append((et, t, pos, ep, px, pos * (px - ep), 2 * cost_side, why))
                pos = 0
        if c[t] == c[t]:
            mark = c[t]
        if pos and t + 1 < n and seg[t + 1] != seg[t]:  # could not get out before the roll: penalised exit
            cash += pos * mark - 2 * cost_side
            trades.append((et, t, pos, ep, mark, pos * (mark - ep), 3 * cost_side, "roll_forced"))
            pos = want = 0
        eq[t], held[t] = cash + pos * mark, pos
        if t < first_bar:
            continue
        # --- decide, using information up to the close of t
        if pos:
            if want == 0:
                continue                                # exit already working
            if last[t]:
                want, why = 0, "roll"
            elif pos * (mark - ep) <= -st0:
                want, why, lock = 0, "stop", pos
            elif t - et >= max_hold:
                want, why, lock = 0, "time", pos
            elif (pos > 0 and xl[t]) or (pos < 0 and xs[t]):
                want, why = 0, "target"
        else:
            if lock and ((lock > 0 and not el[t]) or (lock < 0 and not es[t])):
                lock = 0                                # signal must reset before the same side is retaken
            want = 0
            if not last[t] and stp[t] == stp[t]:
                if el[t] and lock <= 0:
                    want = 1
                elif es[t] and lock >= 0:
                    want = -1
        if leak and want != pos and c[t] == c[t]:
            px = c[t]
            if want:
                pos, ep, et, st0 = want, px, t, stp[t]
                cash -= pos * px + cost_side
            else:
                cash += pos * px - cost_side
                trades.append((et, t, pos, ep, px, pos * (px - ep), 2 * cost_side, why))
                pos = 0
            eq[t], held[t] = cash + pos * mark, pos
    tr = pd.DataFrame(trades, columns=["i_in", "i_out", "side", "px_in", "px_out", "gross", "cost", "why"])
    tr["net"] = tr.gross - tr.cost
    return eq, held, tr


def daily_pnl(eq, day, n_days):
    e = np.zeros(n_days)
    last = np.flatnonzero(np.diff(np.append(day, -1)) != 0)
    e[day[last]] = eq[last]
    return np.diff(np.concatenate([[0.0], e]))


# ------------------------------------------------------------------ metrics
def sharpe(x):
    s = np.std(x, ddof=1) if len(x) > 1 else 0
    return float(np.mean(x) / s * np.sqrt(252)) if s > 0 else 0.0


def newey_west_t(x, lags=5):
    x = np.asarray(x, float)
    n, u = len(x), x - x.mean()
    v = u @ u / n + 2 * sum((1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n for l in range(1, lags + 1))
    return float(x.mean() / np.sqrt(v / n)) if v > 0 else 0.0


def deflated_sharpe(x, n_trials):
    """Bailey & Lopez de Prado: probability the true Sharpe beats the best of N lucky trials.

    The luck benchmark uses the sampling error of a zero-edge Sharpe, 1/sqrt(T). The spread of the trial
    Sharpes themselves would be wrong here: most of it is families losing to costs, not luck.
    """
    from scipy.stats import kurtosis, norm, skew
    x = np.asarray(x, float)
    if x.std() == 0:
        return 0.0
    sr = x.mean() / x.std(ddof=1)
    N = max(n_trials, 2)
    g = 0.5772156649
    sr0 = 1 / np.sqrt(len(x) - 1) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    den = np.sqrt(max(1e-12, 1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) / 4 * sr**2))
    return float(norm.cdf((sr - sr0) * np.sqrt(len(x) - 1) / den))


def summary(pnl, trades=None):
    eq = np.cumsum(pnl)
    dd = float((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()) if len(eq) else 0.0
    out = dict(net_bp=round(float(eq[-1]) if len(eq) else 0, 1), sharpe=round(sharpe(pnl), 2),
               t_stat=round(newey_west_t(pnl), 2), max_dd_bp=round(dd, 1),
               worst_day_bp=round(float(np.min(pnl)), 1) if len(pnl) else 0.0)
    if trades is not None:
        n = len(trades)
        w, l = trades.net[trades.net > 0].sum(), -trades.net[trades.net < 0].sum()
        out |= dict(trades=n, win_pct=round(100 * float((trades.net > 0).mean()), 1) if n else 0.0,
                    avg_net_bp=round(float(trades.net.mean()), 2) if n else 0.0,
                    gross_bp=round(float(trades.gross.sum()), 1), cost_bp=round(float(trades.cost.sum()), 1),
                    profit_factor=round(float(w / l), 2) if l > 0 else float("nan"),
                    avg_days=round(float((trades.i_out - trades.i_in).mean() / BARS_DAY), 1) if n else 0.0)
    return out
