"""Every assumption in the project lives here. Change it here, nowhere else."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_PQ = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
MKT = ROOT / "data" / "mkt"
OUT = ROOT / "out"
for _p in (RAW_PQ, CLEAN, MKT, OUT):
    _p.mkdir(parents=True, exist_ok=True)

# Where the raw CSVs live on this PC: local_paths.json (git-ignored, see local_paths.example.json)
_f = ROOT / "local_paths.json"
_local = json.loads(_f.read_text(encoding="utf-8")) if _f.exists() else {}

PRODUCTS = {
    "SRA": dict(
        name="CME 3M SOFR (SR3)", ccy="USD", tz="America/Chicago",
        raw_dir=Path(_local.get("SRA", ROOT / "data" / "source" / "SRA")), raw_name="SRAc{i}.csv", n_raw=26,
        tick=0.0025,          # finest increment seen in the raw data (front contract)
        trade_tick=0.005,     # increment used for costs on every contract but the front
        bp_value=25.0,        # USD per 1bp per contract, constant by contract design
    ),
}

IS_FRACTION = 0.75            # chronological: first 75% of days in sample, last 25% out of sample
BARS = "10min"
