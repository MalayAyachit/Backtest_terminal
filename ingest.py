"""Step 1 - ingest. Raw LSEG 10-minute CSV -> compact parquet, plus a raw-data audit.

Raw files are never modified. Only bars that actually traded (Last present) are kept;
every rejected row is counted in the audit so nothing disappears silently.

    python ingest.py SRA            # 3M SOFR
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.csv as pc

from config import PRODUCTS, RAW_PQ, OUT

COLS = ["Alias Underlying RIC", "Date-Time", "GMT Offset", "Open", "High", "Low", "Last", "Volume"]


def ingest_one(args):
    prod, i = args
    p = PRODUCTS[prod]
    path = p["raw_dir"] / p["raw_name"].format(i=i)
    tab = pc.read_csv(
        path,
        read_options=pc.ReadOptions(use_threads=False, block_size=1 << 20),
        convert_options=pc.ConvertOptions(
            include_columns=COLS,
            column_types={"Alias Underlying RIC": "string", "Date-Time": "string",
                          **{c: "float64" for c in COLS[2:]}},
        ),
    )
    n = tab.num_rows
    tab = tab.filter(tab["Last"].is_valid())
    d = tab.to_pandas()
    d.columns = ["contract", "ts", "gmt", "open", "high", "low", "close", "volume"]
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    loc = d.ts.dt.tz_convert(p["tz"])
    off = (loc.dt.tz_localize(None) - d.ts.dt.tz_localize(None)).dt.total_seconds() / 3600
    tick = d.close / p["tick"]
    aud = dict(
        file=path.name, raw_rows=n, traded=len(d), traded_pct=round(100 * len(d) / n, 1),
        first=str(d.ts.min())[:16], last=str(d.ts.max())[:16],
        monotonic=bool(d.ts.is_monotonic_increasing), dup_ts=int(d.ts.duplicated().sum()),
        px_min=float(d.close.min()), px_max=float(d.close.max()),
        off_tick=int((np.abs(tick - tick.round()) > 1e-4).sum()),
        max_bar_jump_bp=round(float(d.close.diff().abs().max() * 100), 2),
        no_volume=int((d.volume.fillna(0) <= 0).sum()),
        bad_ohlc=int(((d.high < d[["open", "close", "low"]].max(axis=1) - 1e-9)
                      | (d.low > d[["open", "close"]].min(axis=1) + 1e-9)).sum()),
        gmt_offset_mismatch=int((off != d.gmt).sum()),
        saturday=int((loc.dt.dayofweek == 5).sum()), sunday=int((loc.dt.dayofweek == 6).sum()),
        n_contracts=int(d.contract.nunique()),
    )
    slots = loc.dt.strftime("%H:%M").value_counts().to_dict() if i in (1, 2, 5) else None
    d["contract"] = d.contract.astype("category")
    d[["open", "high", "low", "close", "volume"]] = d[["open", "high", "low", "close", "volume"]].astype("float32")
    d.drop(columns="gmt").to_parquet(RAW_PQ / f"{prod}_{i}.parquet", index=False)
    return aud, slots


if __name__ == "__main__":
    prod = sys.argv[1]
    t0 = time.time()
    n = PRODUCTS[prod]["n_raw"]
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(ingest_one, [(prod, i) for i in range(1, n + 1)]))
    df = pd.DataFrame([r[0] for r in res])
    df.to_csv(OUT / f"audit_raw_{prod}.csv", index=False)
    json.dump({k: r[1] for k, r in enumerate(res, 1) if r[1]}, open(OUT / f"slots_{prod}.json", "w"))
    print(df.iloc[:, :10].to_string(index=False))
    print(df[["file"] + list(df.columns[10:])].to_string(index=False))
    print("sec", round(time.time() - t0, 1))
