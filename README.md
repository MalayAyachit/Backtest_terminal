# STIR lab: 3M SOFR futures backtesting

A look-ahead-free backtest engine, risk models, rate simulations and a Bloomberg-style terminal for 3-month SOFR futures (SR3).

**Result so far:** none of ten strategy families has a reliable edge after costs. The best in-sample one, outright momentum (Sharpe 0.61), lost money out of sample.

## Set up

Python 3.14 was used. Market data is licensed and is **not** in this repository.

```powershell
pip install -r requirements.txt
```

Copy `local_paths.example.json` to `local_paths.json` and point it at a folder of LSEG 10-minute files named `SRAc1.csv` to `SRAc26.csv`. Then run everything:

```powershell
python run_all.py
```

```powershell
python dashboard.py
```

Open http://localhost:8050. `python run_all.py test` runs only the bias tests.

## Files, in the order they run

| File | Job |
|---|---|
| `config.py` | Every path, tick size and split setting |
| `ingest.py` | Raw LSEG CSV to parquet, plus a raw-data audit. Never changes the raw files |
| `market.py` | SOFR, 13-week T-bill, dollar index (DXY) |
| `clean.py` | Real quarterly contracts, DST, holidays, halts, expiry. Writes a log of every row removed |
| `engine.py` | Panel, structures, costs, execution loop, metrics |
| `strategies.py` | Structure families and entry/exit rules. **Add new ideas here** |
| `research.py` | Picks parameters on the first 75%, scores the last 25% once |
| `analysis.py` | Correlation, PCA, stationarity, FOMC, Vasicek/CIR, Monte Carlo, VaR |
| `old_audit.py` | Splits the original notebook's P&L into roll jumps and real moves |
| `test_bias.py` | Look-ahead and accounting tests |
| `dashboard.py` | The terminal |

Results land in `out/`.

## Guides

- [Metrics and maths](docs/metrics-and-maths.pdf): every metric, with its formula
- [Terminal user guide](docs/terminal-user-guide.pdf): the pages, testing an idea, reading the simulations
- [Findings and roadmap](docs/findings-and-roadmap.pdf)
- [Strategies to test and a STIR learning path](docs/learning-path.md)

## Three rules that keep results honest

1. Choose on the in-sample data only. The lab logs every out-of-sample look in `out/oos_log.csv`.
2. Any new strategy must pass `test_bias.py` first.
3. Read the deflated Sharpe, not the best Sharpe. Trying 180 settings will always find a good-looking one.
