"""Step 7 - market structure, macro links, stochastic models, Monte Carlo and FRM risk.

    python analysis.py       -> out/analysis.json, out/curve.parquet, out/changes.parquet, out/mc.npz ...
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, norm

from config import CLEAN, MKT, OUT
from engine import BARS_DAY, load_panel, sharpe, split_day
from market import risk_free

# FOMC decision dates (2023-26 from the user's FED Cal.csv; 2022 from the Fed's published calendar)
FOMC = pd.to_datetime("""2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29""".split())


def daily(p):
    """Same-contract daily close-to-close and open-to-close yield changes in bp, by rank."""
    nd = len(p.days)
    C3, O3 = p.C.reshape(nd, BARS_DAY, -1), p.O.reshape(nd, BARS_DAY, -1)
    last = pd.DataFrame(C3[:, -1]).ffill(limit=1).to_numpy()
    cc, oc = np.full((nd, 12), np.nan), np.full((nd, 12), np.nan)
    first = np.full(last.shape, np.nan)
    for b in range(5, -1, -1):
        first = np.where(np.isnan(O3[:, b]), first, O3[:, b])
    for d in range(1, nd):
        k = p.front[d] + np.arange(12)
        cc[d] = -(last[d, k] - last[d - 1, k]) * 100
        oc[d] = -(last[d, k] - first[d, k]) * 100
    cols = [f"q{i}" for i in range(1, 13)]
    return pd.DataFrame(cc, p.days, cols), pd.DataFrame(oc, p.days, cols), last


def cm_curve(p, last, months=(3, 6, 9, 12, 18, 24, 30)):
    """Constant-maturity implied 3M forward rates: interpolated, so no roll jumps."""
    st = pd.to_datetime(pd.read_parquet(CLEAN / "SRA_contracts.parquet").start).values.astype("datetime64[D]").astype(int)
    dn = p.days.values.astype("datetime64[D]").astype(int)
    out = np.full((len(dn), len(months)), np.nan)
    for i, d in enumerate(dn):
        ok = np.isfinite(last[i]) & (st > d)
        if ok.sum() > 5:
            out[i] = np.interp(d + np.array(months) * 30.4375, st[ok], 100 - last[i][ok])
    return pd.DataFrame(out, p.days, [f"{m}M" for m in months])


def hac(y, X, lags=5):
    X = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    Z = X * e[:, None]
    S = Z.T @ Z + sum((1 - l / (lags + 1)) * (Z[l:].T @ Z[:-l] + Z[:-l].T @ Z[l:]) for l in range(1, lags + 1))
    iv = np.linalg.inv(X.T @ X)
    return b, b / np.sqrt(np.diag(iv @ S @ iv)), 1 - e.var() / y.var()


def adf(x, lags=5):
    """Augmented Dickey-Fuller t-stat (constant). 5% critical value is about -2.86."""
    x = np.asarray(x, float)
    dx = np.diff(x)
    Y = dx[lags:]
    X = np.column_stack([np.ones(len(Y)), x[lags:-1]] + [dx[lags - j:-j] for j in range(1, lags + 1)])
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    se = np.sqrt(e @ e / (len(Y) - X.shape[1]) * np.linalg.inv(X.T @ X)[1, 1])
    return float(b[1] / se), float(-np.log(2) / np.log(1 + b[1])) if -1 < b[1] < 0 else float("inf")


def garch(r):
    """GARCH(1,1) by Gaussian MLE. Returns omega, alpha, beta."""
    v0 = r.var()

    def nll(q):
        a, b = 1 / (1 + np.exp(-q[0])) * .3, 1 / (1 + np.exp(-q[1]))
        if a + b >= .9995:
            return 1e9
        return -np.sum(norm.logpdf(r, 0, np.sqrt(filt(r, v0 * (1 - a - b), a, b, v0))))
    q = minimize(nll, [-1.0, 2.0], method="Nelder-Mead", options=dict(maxiter=300)).x
    a, b = 1 / (1 + np.exp(-q[0])) * .3, 1 / (1 + np.exp(-q[1]))
    return v0 * (1 - a - b), a, b


def filt(r, w, a, b, v0):
    h, v = np.empty(len(r)), v0
    for i, x in enumerate(r.tolist()):       # h[i] uses returns up to i-1 only
        h[i] = v
        v = w + a * x * x + b * v
    return h


def kupiec(hit, p):
    n, x = len(hit), int(hit.sum())
    f = min(max(x / n, 1e-9), 1 - 1e-9)
    lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - f) - x * np.log(f))
    return float(1 - chi2.cdf(lr, 1))


def christoffersen(hit):
    a, b = hit[:-1].astype(int), hit[1:].astype(int)
    n00, n01, n10, n11 = [int(((a == i) & (b == j)).sum()) for i in (0, 1) for j in (0, 1)]
    if n10 + n11 == 0 or n01 + n11 == 0:
        return float("nan")
    ll = lambda q, x0, x1: (x0 * np.log(1 - q) if x0 else 0) + (x1 * np.log(q) if x1 else 0)
    q0, q1, q = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / (len(a))
    return float(1 - chi2.cdf(-2 * (ll(q, n00 + n10, n01 + n11) - ll(q0, n00, n01) - ll(q1, n10, n11)), 1))


def block_boot(x, horizon, n, rng, block=10):
    st = rng.integers(0, len(x) - block, (n, horizon // block + 1))
    return x[(st[:, :, None] + np.arange(block)).reshape(n, -1)[:, :horizon]]


if __name__ == "__main__":
    A = {}
    rng = np.random.default_rng(42)
    p = load_panel("SRA")
    s0, s1 = split_day(p.days)
    cc, oc, last = daily(p)
    cv = cm_curve(p, last)
    cc, oc, cv = cc.iloc[s0:], oc.iloc[s0:], cv.iloc[s0:].ffill()
    nI = s1 - s0
    mk = pd.read_parquet(MKT / "daily.parquet")

    # ---------------- risk-free, compounded over the exact windows
    rf = {}
    for nm, col, act in (("USD SOFR", "sofr", 360), ("USD 3M T-bill", "irx", 360)):
        rf[nm] = {}
        for w, (a, b) in dict(IS=(cc.index[0], cc.index[nI]), OOS=(cc.index[nI], cc.index[-1]), Full=(cc.index[0], cc.index[-1])).items():
            g, ann = risk_free(mk.loc[a:b, col], act)
            rf[nm][w] = [round(ann, 3), round((g - 1) * 100, 2)]
    A["risk_free"] = rf
    pd.DataFrame({(k, w): v for k, d in rf.items() for w, v in d.items()}, index=["annualised_pct", "total_pct"]).T.to_csv(OUT / "risk_free.csv")

    # ---------------- correlations (contemporaneous, daily changes)
    m = mk.reindex(cc.index, method="ffill")
    X = pd.DataFrame({"SOFR q2": cc.q2, "SOFR q4": cc.q4, "SOFR q8": cc.q8, "SOFR q12": cc.q12,
                      "q4-q8 slope": cc.q4 - cc.q8, "3M bill": m.irx.diff() * 100,
                      "DXY": np.log(m.dxy).diff() * 1e4})
    A["corr_is"], A["corr_oos"] = X.iloc[:nI].corr().round(2).to_dict(), X.iloc[nI:].corr().round(2).to_dict()
    roll = pd.DataFrame({f"SOFR {q} vs DXY": X[f"SOFR {q}"].rolling(60).corr(X.DXY) for q in ("q2", "q4", "q8")})
    roll.to_parquet(OUT / "rollcorr.parquet")
    cc.to_parquet(OUT / "changes.parquet")
    cv.to_parquet(OUT / "curve.parquet")

    # ---------------- does yesterday's DXY predict today's SOFR open-to-close move?
    pred = []
    for y in ("q2", "q4", "q8"):
        for x in ("DXY", "SOFR q4"):
            d = pd.concat([oc[y], X[x].shift(1)], axis=1).dropna()
            i = d.index < cc.index[nI]
            b, t, r2 = hac(d[i].iloc[:, 0].to_numpy(), d[i].iloc[:, 1].to_numpy())
            yo, xo = d[~i].iloc[:, 0].to_numpy(), d[~i].iloc[:, 1].to_numpy()
            r2o = 1 - ((yo - b[0] - b[1] * xo) ** 2).sum() / ((yo - d[i].iloc[:, 0].mean()) ** 2).sum()
            pred.append(dict(target=y, predictor=f"{x} (t-1)", beta=round(b[1], 4), t_IS=round(t[1], 2),
                             R2_IS_pct=round(100 * r2, 2), R2_OOS_pct=round(100 * r2o, 2)))
    A["predict"] = pred

    # ---------------- PCA of the constant-maturity curve, fitted in sample
    dc = cv.diff().dropna() * 100
    I = dc.index < cc.index[nI]
    w, V = np.linalg.eigh(np.cov(dc[I].T))
    o = np.argsort(w)[::-1]
    V = V[:, o] * np.sign(V[-1, o])
    ex = w[o] / w.sum()
    vo = np.var(dc[~I].to_numpy() @ V, axis=0)
    A["pca"] = dict(tenors=list(cv.columns), load=V[:, :3].T.round(3).tolist(), explained_is=(100 * ex[:3]).round(1).tolist(),
                    explained_oos=(100 * vo[:3] / vo.sum()).round(1).tolist())

    # ---------------- is anything mean-reverting? (IS only)
    mr = {}
    for nm, s in {"12M rate": cv["12M"], "12M-24M slope": cv["12M"] - cv["24M"], "6M-12M slope": cv["6M"] - cv["12M"],
                  "6-12-18 fly": cv["6M"] - 2 * cv["12M"] + cv["18M"], "12-18-24 fly": cv["12M"] - 2 * cv["18M"] + cv["24M"]}.items():
        t, hl = adf(s.iloc[:nI] * 100)
        mr[nm] = dict(adf_t=round(t, 2), half_life_days=round(hl, 1) if np.isfinite(hl) else None, stationary_5pct=t < -2.86)
    A["mean_reversion"] = mr

    # ---------------- FOMC event study and intraday volatility
    ev = cc.index.isin(FOMC)
    pv = np.roll(ev, -1)
    A["fomc"] = {q: dict(fomc=round(float(cc[q][ev].abs().mean()), 2), other=round(float(cc[q][~ev].abs().mean()), 2),
                         day_before=round(float(cc[q][pv].abs().mean()), 2)) for q in ("q1", "q2", "q4", "q8")}
    C3 = p.C.reshape(len(p.days), BARS_DAY, -1)[s0:]
    d4 = np.stack([np.diff(C3[i][:, p.front[s0 + i] + 3]) * 100 for i in range(len(C3))])
    A["intraday"] = dict(labels=[f"{7 + (b * 10) // 60:02d}:{(b * 10) % 60:02d}" for b in range(1, BARS_DAY)],
                         other=np.nanmean(np.abs(d4[~ev]), 0).round(3).tolist(), fomc=np.nanmean(np.abs(d4[ev]), 0).round(3).tolist())

    # ---------------- stochastic models of the 12M rate, calibrated IS, judged on the OOS path
    r = cv["12M"].to_numpy()
    ri, ro = r[:nI], r[nI - 1:]
    H, N, dt = len(ro) - 1, 10_000, 1 / 252
    slope, icpt = np.polyfit(ri[:-1], ri[1:], 1)
    e = ri[1:] - icpt - slope * ri[:-1]
    se = e.std(ddof=2) / (ri[:-1].std() * np.sqrt(nI - 1))
    a = -np.log(slope) / dt
    theta, sig = icpt / (1 - slope), e.std(ddof=2) * np.sqrt(-2 * np.log(slope) / (dt * (1 - slope**2)))
    xs = np.column_stack([1 / np.sqrt(ri[:-1]), np.sqrt(ri[:-1])])         # CIR by weighted least squares
    q = np.linalg.lstsq(xs, np.diff(ri) / np.sqrt(ri[:-1]), rcond=None)[0]
    ck, cs = -q[1] / dt, (np.diff(ri) / np.sqrt(ri[:-1]) - xs @ q).std() / np.sqrt(dt)
    ct = q[0] / (ck * dt)
    dr = np.diff(ri)
    Z = rng.standard_normal((N, H))
    paths = {"Random walk": ro[0] + np.cumsum(Z * dr.std(), 1), "Bootstrap": ro[0] + np.cumsum(block_boot(dr - dr.mean(), H, N, rng), 1)}
    v, c = np.full(N, ro[0]), np.full(N, ro[0])
    Pv, Pc = np.empty((N, H)), np.empty((N, H))
    for h in range(H):
        v = theta + (v - theta) * slope + e.std(ddof=2) * Z[:, h]
        c = np.maximum(c + ck * (ct - c) * dt + cs * np.sqrt(np.maximum(c, 0) * dt) * Z[:, h], 0)
        Pv[:, h], Pc[:, h] = v, c
    paths |= {"Vasicek": Pv, "CIR": Pc}
    mc, fan = {}, {}
    for nm, P in paths.items():
        qs = np.quantile(P, [.05, .25, .5, .75, .95], axis=0)
        fan[nm.replace(" ", "_")] = qs
        mc[nm] = dict(median_end=round(float(qs[2, -1]), 2), p05_end=round(float(qs[0, -1]), 2), p95_end=round(float(qs[4, -1]), 2),
                      realised_end=round(float(ro[-1]), 2), realised_pctile=round(100 * float((P[:, -1] < ro[-1]).mean()), 1),
                      days_inside_90=round(100 * float(((ro[1:] >= qs[0]) & (ro[1:] <= qs[4])).mean()), 1))
    A["models"] = dict(vasicek=dict(speed=round(a, 3), half_life_days=round(np.log(2) / a * 252, 0), mean=round(theta, 2),
                                    vol_bp=round(sig * 100, 0), phi=round(slope, 5), t_mean_reversion=round((slope - 1) / se, 2)),
                       cir=dict(speed=round(ck, 3), mean=round(ct, 2), sigma=round(cs, 3)), mc=mc)
    np.savez_compressed(OUT / "mc.npz", hist=r, dates=cv.index.values.astype("datetime64[D]").astype(str), n_is=nI, **fan)

    # ---------------- VaR / ES, long 1 lot of q4 (P&L in bp = minus yield change), rolling and causal
    x = -cc.q4.fillna(0).to_numpy()
    W = 250
    w_, a_, b_ = garch(x[:nI])
    h = filt(x, w_, a_, b_, x[:nI].var())
    ew = filt(x, 0, .06, .94, x[:50].var())
    risk, series = [], {}
    for cl in (.95, .99):
        zq, T = norm.ppf(cl), np.arange(W, len(x))
        hs = np.array([-np.quantile(x[t - W:t], 1 - cl) for t in T])
        cand = {"Historical 250d": hs, "Normal 250d": np.array([zq * x[t - W:t].std() for t in T]),
                "EWMA 0.94": zq * np.sqrt(ew[W:]), "GARCH(1,1)": zq * np.sqrt(h[W:])}
        for nm, va in cand.items():
            hit = -x[W:] > va
            risk.append(dict(model=nm, level=cl, avg_var_bp=round(float(va.mean()), 1), avg_var_usd=round(25 * float(va.mean())),
                             breaches=int(hit.sum()), expected=round((1 - cl) * len(hit), 1), kupiec_p=round(kupiec(hit, 1 - cl), 3),
                             indep_p=round(christoffersen(hit), 3), es_realised_bp=round(float(-x[W:][hit].mean()), 1) if hit.any() else None))
            if cl == .99:
                series[nm] = va
    pd.DataFrame(series | {"pnl": x[W:]}, index=cc.index[W:]).to_parquet(OUT / "var.parquet")
    A["var"], A["garch"] = risk, dict(omega=round(w_, 4), alpha=round(a_, 3), beta=round(b_, 3), persistence=round(a_ + b_, 3))
    wd = cc.q4.abs().nlargest(8).index
    A["stress"] = [dict(date=str(d.date()), q2=round(float(cc.q2[d]), 1), q4=round(float(cc.q4[d]), 1), q8=round(float(cc.q8[d]), 1),
                        pnl_long_q4_usd=round(-25 * float(cc.q4[d]))) for d in wd]

    # ---------------- strategy Monte Carlo: what did IS lead us to expect, and where did OOS land?
    pnl = pd.read_parquet(OUT / "pnl.parquet")
    sm = {}
    for c_ in pnl:
        y = pnl[c_].to_numpy()
        B = block_boot(y[:nI], len(y) - nI, 5000, rng)
        eq = B.cumsum(1)
        dd = (np.maximum.accumulate(np.maximum(eq, 0), 1) - eq).max(1)
        sm[c_] = dict(exp_oos_bp=round(float(eq[:, -1].mean()), 0), p05=round(float(np.quantile(eq[:, -1], .05)), 0),
                      p95=round(float(np.quantile(eq[:, -1], .95)), 0), realised=round(float(y[nI:].sum()), 0),
                      realised_pctile=round(100 * float((eq[:, -1] < y[nI:].sum()).mean()), 1),
                      p_loss=round(100 * float((eq[:, -1] < 0).mean()), 0), dd_p95=round(float(np.quantile(dd, .95)), 0))
    A["strategy_mc"] = sm
    json.dump(A, open(OUT / "analysis.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    for k in ("risk_free", "predict", "pca", "mean_reversion", "fomc", "models", "garch", "var", "stress", "strategy_mc"):
        print("==", k)
        v = A[k]
        print(pd.DataFrame(v).to_string() if isinstance(v, list) or k in ("mean_reversion", "fomc", "strategy_mc") else json.dumps(v, default=str))
    print("== corr IS\n", X.iloc[:nI].corr().round(2).to_string(), "\n== corr OOS\n", X.iloc[nI:].corr().round(2).to_string())
