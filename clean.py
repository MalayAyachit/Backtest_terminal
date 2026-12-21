"""Step 3 - clean. Continuation files -> one price history per REAL quarterly contract.

Why by contract: LSEG's SRAc1..c9 mix serial months with quarterlies, so a fixed "c1-c2" is not one
instrument, and every roll puts a jump in the series that nobody could have traded. Rebuilding by
contract removes both problems, and no back-adjustment (which leaks future rolls) is needed.

Rules, all of them causal:
  1. keep H/M/U/Z contracts only
  2. drop exact duplicates from the same contract sitting in several continuation files
  3. UTC -> exchange-local time with the IANA database, so DST is right on both sides
  4. trading date = local time + 7h (sessions open 17:00 local the evening before); a session that
     lands on Saturday/Sunday belongs to the next Monday (Sunday-evening bars are KEPT)
  5. drop bars inside the daily halt and on exchange holidays
  6. drop bars after last trade date; no filling, no interpolation, no spike "repair"
Suspicious prints are counted, not altered: spotting a spike needs the next bar, i.e. the future.

    python clean.py SRA
"""
import re
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday)
from pandas.tseries.offsets import CustomBusinessDay

from config import CLEAN, OUT, PRODUCTS, RAW_PQ

MONTH = dict(zip("FGHJKMNQUVXZ", range(1, 13)))


class CMERates(AbstractHolidayCalendar):
    """Days with no regular CME rates session (Globex trades a thin, shortened session on some)."""
    rules = [Holiday("New Year", month=1, day=1, observance=nearest_workday), USMartinLutherKingJr, USPresidentsDay,
             GoodFriday, USMemorialDay,
             Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
             Holiday("Independence Day", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


CAL = {"SRA": CMERates()}


@lru_cache(None)
def holidays(prod):
    return CAL[prod].holidays("2018-01-01", "2032-12-31")


def bday(prod, n):
    return CustomBusinessDay(n, holidays=list(holidays(prod)))


def parse(code):
    """'SRAZ8' -> 2018-12, 'SRAH26' -> 2026-03. One-digit years are 2018-2027 in this data set."""
    m = re.search(r"([FGHJKMNQUVXZ])(\d{1,2})(?:\^\d)?$", code)
    mon, y = MONTH[m[1]], int(m[2])
    year = 2000 + y if len(m[2]) == 2 else (2010 + y if y >= 8 else 2020 + y)
    return year, mon


def nth_weekday(year, month, wd, n):
    d = pd.Timestamp(year, month, 1)
    return d + pd.Timedelta(days=(wd - d.dayofweek) % 7 + 7 * (n - 1))


def contract_dates(prod, year, mon):
    """(start of the underlying 3M rate period, last trading date)."""
    start = nth_weekday(year, mon, 2, 3)    # accrues from 3rd Wed of the named month to 3rd Wed three months on
    e = start + pd.DateOffset(months=3)
    return start, nth_weekday(e.year, e.month, 2, 3) - bday(prod, 1)


def trade_date(ts_utc, tz):
    loc = ts_utc.dt.tz_convert(tz)
    d = (loc.dt.tz_localize(None) + pd.Timedelta(hours=7)).dt.normalize()
    dow = d.dt.dayofweek
    return d + pd.to_timedelta(np.where(dow == 5, 2, np.where(dow == 6, 1, 0)), unit="D"), loc


def clean(prod):
    p = PRODUCTS[prod]
    log, parts = [], []
    n_all = 0
    for i in range(1, p["n_raw"] + 1):
        d = pd.read_parquet(RAW_PQ / f"{prod}_{i}.parquet")
        n_all += len(d)
        info = {c: parse(c) for c in d.contract.cat.categories}
        q = {c for c, (y, m) in info.items() if m in (3, 6, 9, 12)}
        d = d[d.contract.isin(q)].copy()
        d["contract"] = d.contract.astype(str).map({c: f"{info[c][0]}-{info[c][1]:02d}" for c in q})
        d["src"] = np.int8(i)
        parts.append(d)
    x = pd.concat(parts, ignore_index=True)
    del parts
    log.append(("traded bars in continuation files", n_all, 0))
    log.append(("serial-month bars removed", len(x), n_all - len(x)))

    x = x.sort_values(["contract", "ts", "src"], kind="stable")
    conflicts = x.duplicated(["contract", "ts"], keep=False) & ~x.duplicated(["contract", "ts", "close"], keep=False)
    n = len(x)
    x = x.drop_duplicates(["contract", "ts"], keep="first")
    log.append((f"duplicate contract-bars removed ({int(conflicts.sum())} price conflicts)", len(x), n - len(x)))

    x["td"], loc = trade_date(x.ts, p["tz"])
    minutes = loc.dt.hour * 60 + loc.dt.minute
    halt = (minutes >= 16 * 60) & (minutes < 17 * 60)
    n = len(x)
    x = x[~halt]
    log.append(("daily-halt bars removed", len(x), n - len(x)))

    n = len(x)
    x = x[~x.td.isin(holidays(prod))]
    log.append(("holiday-session bars removed", len(x), n - len(x)))

    cd = pd.DataFrame({c: contract_dates(prod, int(c[:4]), int(c[5:])) for c in sorted(x.contract.unique())},
                      index=["start", "last_trade"]).T
    n = len(x)
    x = x[x.td <= pd.to_datetime(x.contract.map(cd.last_trade))]
    log.append(("bars after last trade date removed", len(x), n - len(x)))

    g = x.groupby("contract", sort=False)
    dp = g.close.diff() * 100
    nx = g.close.diff(-1).mul(-100)
    spike = (dp.abs() > 10) & (nx.abs() > 10) & (np.sign(dp) != np.sign(nx)) & ((dp + nx).abs() < 3)
    log.append(("isolated >10bp print-and-revert bars FLAGGED, kept", len(x), int(spike.sum())))

    loc = x.ts.dt.tz_convert(p["tz"])
    x["tod"] = (loc.dt.hour * 60 + loc.dt.minute).astype("int16")
    x["contract"] = x.contract.astype("category")
    x = x.sort_values(["contract", "ts"])
    x.to_parquet(CLEAN / f"{prod}.parquet", index=False)
    cd.to_parquet(CLEAN / f"{prod}_contracts.parquet")
    lg = pd.DataFrame(log, columns=["step", "rows_left", "rows_affected"])
    lg.to_csv(OUT / f"clean_log_{prod}.csv", index=False)
    return x, cd, lg, dp


if __name__ == "__main__":
    prod = sys.argv[1]
    x, cd, lg, dp = clean(prod)
    print(lg.to_string(index=False))
    print("contracts:", len(cd), cd.index[0], "->", cd.index[-1])
    x["dp"] = dp
    top = x.loc[dp.abs().nlargest(12).index, ["ts", "contract", "close", "dp", "volume", "src"]]
    print("largest within-contract moves (bp):\n", top.to_string(index=False))
    days = x.groupby("td").agg(bars=("ts", "nunique"), vol=("volume", "sum"))
    allb = pd.bdate_range(days.index.min(), days.index.max())
    miss = [d for d in allb if d not in days.index and d not in holidays(prod)]
    print("trading days:", len(days), "| weekday gaps not explained by a holiday:", [str(d.date()) for d in miss])
    med = days.bars.rolling(60, min_periods=20).median()
    print("thin days (<40% of trailing median):", [(str(i.date()), int(b)) for i, b in days.bars[days.bars < 0.4 * med].items()])
    print("bars/day by year:", days.bars.groupby(days.index.year).median().to_dict())
