"""Step 2 - external daily data for the sample window: US risk-free rates and the dollar index.

Public sources, no key needed:
  sofr      New York Fed API       USD risk-free (overnight, secured)
  irx       Yahoo ^IRX             13-week US T-bill discount rate, 3M cross-check
  dxy       Yahoo DX-Y.NYB         US dollar index

A value dated D is only usable by a signal on a LATER date (SOFR for D is published on D+1, and
the Yahoo daily close post-dates most of the futures session). `load_daily(lag=1)` enforces it.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from config import MKT

START, END = "2018-12-01", "2026-05-31"
UA = {"User-Agent": "python-requests research script"}


def sofr():
    u = f"https://markets.newyorkfed.org/api/rates/secured/sofr/search.json?startDate={START}&endDate={END}"
    r = requests.get(u, headers=UA, timeout=30)
    r.raise_for_status()
    d = pd.DataFrame(r.json()["refRates"])
    return d.set_index(pd.to_datetime(d.effectiveDate)).percentRate.astype(float).sort_index().rename("sofr")


def yahoo():
    import yfinance as yf
    out = {}
    for t, n in (("DX-Y.NYB", "dxy"), ("^IRX", "irx")):
        x = yf.Ticker(t).history(start=START, end=END, auto_adjust=False)["Close"]
        x.index = pd.to_datetime(x.index.strftime("%Y-%m-%d"))
        out[n] = x[~x.index.duplicated(keep="last")]
    return pd.DataFrame(out)


def load_daily(lag=1):
    """Business-day panel, forward-filled, then shifted `lag` business days so row D holds only
    what was already published before D."""
    d = pd.read_parquet(MKT / "daily.parquet")
    return d.shift(lag)


def risk_free(series, act):
    """Compounded annualised rate and growth factor from a daily overnight rate."""
    s = series.dropna()
    days = np.diff(s.index.values).astype("timedelta64[D]").astype(int)
    g = np.prod(1 + s.values[:-1] / 100 * days / act)
    yrs = days.sum() / 365.25
    return g, (g ** (1 / yrs) - 1) * 100


if __name__ == "__main__":
    jobs = dict(sofr=sofr, yahoo=yahoo)
    with ThreadPoolExecutor(2) as ex:
        fut = {k: ex.submit(f) for k, f in jobs.items()}
    ok, bad = {}, 0
    for k, f in fut.items():
        try:
            ok[k] = f.result()
            print(f"OK   {k:8s} rows={len(ok[k])} {ok[k].index.min().date()} -> {ok[k].index.max().date()}")
        except Exception as e:
            bad += 1
            print(f"FAIL {k}: {type(e).__name__}: {str(e)[:160]}")
    if bad:
        sys.exit(1)
    raw = pd.concat([ok["sofr"], ok["yahoo"]], axis=1, sort=True)
    raw.to_parquet(MKT / "daily_raw.parquet")
    d = raw.ffill(limit=5).reindex(pd.bdate_range("2018-12-03", END), method="ffill")
    d.to_parquet(MKT / "daily.parquet")
    d.to_csv(MKT / "daily.csv")
    print(d.isna().sum().to_dict())
    print(d.describe().round(3).to_string())
