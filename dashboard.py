"""STIR terminal.   python dashboard.py   then open http://localhost:8050

Everything shown is read from out/ or computed live by the same engine the tests cover. The LAB is
in-sample by default; revealing out-of-sample is logged, because each look uses that data up.
"""
import json
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html
from plotly.subplots import make_subplots

from config import OUT
from engine import Costs, load_panel, split_day, summary
from strategies import FAMILIES, run_one

BG, PANEL, INK, DIM, GRID, AMBER = "#000000", "#0b0b0b", "#efefef", "#9c9c9c", "#262626", "#ffa028"
S = ["#338ced", "#e76624", "#00a888", "#d28e05"]
GOOD, BAD = "#53c556", "#eb6263"
J = lambda f: json.load(open(OUT / f))
R, A = J("research.json"), J("analysis.json")
PNL = pd.read_parquet(OUT / "pnl.parquet")
NAMES = {f"{b['family']}_{b['kind']}": b for b in R["best"]}
KIND = {"MR": "Mean reversion", "MOM": "Momentum"}


@lru_cache(1)
def panel():
    p = load_panel("SRA")
    s0, s1 = split_day(p.days)
    return p, p.cut(s1), s0, s1


# ------------------------------------------------------------------ building blocks
def style(f, h=300, y=None, **kw):
    f.update_layout(height=h, paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color=DIM, size=11, family="Consolas, monospace"),
                    margin=dict(l=52, r=16, t=30, b=32), hovermode="x unified", legend=dict(orientation="h", y=1.14, x=0, font_color=INK),
                    hoverlabel=dict(bgcolor="#191919", font_color=INK), **kw)
    f.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#474747")
    f.update_yaxes(gridcolor=GRID, zerolinecolor="#474747", title_text=y, title_font_size=11)
    return f


def oos_mark(f, x=None, **kw):
    x = x or R["oos"]
    f.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line=dict(color=AMBER, width=1), **kw)
    f.add_annotation(x=x, y=1, yref="paper", text=" OUT OF SAMPLE →", showarrow=False, xanchor="left", yanchor="top", font=dict(color=AMBER, size=10))
    return f


def card(title, *kids, note=None, cls=""):
    return html.Div([html.Div(title, className="ct"), *kids, html.Div(note, className="note") if note else None], className="card " + cls)


def graph(f, i=None):
    return dcc.Graph(figure=f, config=dict(displayModeBar=False), **({"id": i} if i else {}))


def table(df, signed=()):
    def cell(c, v):
        num = isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
        k = ("n " if num else "") + ("pos" if num and c in signed and v > 0 else "neg" if num and c in signed and v < 0 else "")
        t = "–" if v is None or (num and v != v) else (f"{v:+,.2f}".rstrip("0").rstrip(".") if num and c in signed else f"{v:,}" if num else str(v))
        return html.Td(t, className=k)
    num = {c: pd.api.types.is_numeric_dtype(df[c]) for c in df}
    return html.Div(html.Table([html.Thead(html.Tr([html.Th(c, className="n" if num[c] else "") for c in df])),
                                html.Tbody([html.Tr([cell(c, v) for c, v in zip(df.columns, r)]) for r in df.itertuples(index=False)])]), className="tw")


def tile(k, v, sub="", tone=""):
    return html.Div([html.Div(k, className="tk"), html.Div(v, className="tv " + tone), html.Div(sub, className="ts")], className="tile")


def grid(*k, cols=2):
    return html.Div(k, className=f"g g{cols}")


# ------------------------------------------------------------------ pages
def page_home():
    rf = A["risk_free"]
    d = pd.DataFrame([{"Strategy": f"{b['family']} {KIND[b['kind']]}", "Look / entry / exit": f"{b['look']}d / {b['entry']} / {b['exit']}",
                       "IS bp": b["is"]["net_bp"], "IS Sharpe": b["is"]["sharpe"], "IS t": b["is"]["t_stat"], "Deflated prob": b["dsr_is"],
                       "OOS bp": b["oos"]["net_bp"], "OOS Sharpe": b["oos"]["sharpe"], "OOS t": b["oos"]["t_stat"], "OOS trades": b["oos"]["trades"],
                       "OOS win %": b["oos"]["win_pct"], "OOS max DD bp": b["oos"]["max_dd_bp"], "OOS cost bp": b["oos"]["cost_bp"]} for b in R["best"]])
    f = go.Figure()
    top = sorted(NAMES, key=lambda k: -NAMES[k]["is"]["sharpe"])[:3]
    for c, k in zip(S, top):
        f.add_scatter(x=PNL.index, y=PNL[k].cumsum(), name=f"{NAMES[k]['family']} {KIND[NAMES[k]['kind']]}", line=dict(color=c, width=2), hovertemplate="%{y:+.0f} bp")
    oos_mark(style(f, 320, "net bp, 1 lot each"))
    win = sum(b["oos"]["t_stat"] > 2 for b in R["best"])
    return [html.Div([tile("STRATEGIES WITH OOS t > 2", f"{win} of {len(R['best'])}", f"{R['n_trials']} configurations tried", "neg" if not win else "pos"),
                      tile("BEST IS SHARPE", f"{max(b['is']['sharpe'] for b in R['best']):+.2f}", f"deflated probability {max(b['dsr_is'] for b in R['best']):.2f}"),
                      tile("USD RISK-FREE (SOFR)", f"{rf['USD SOFR']['Full'][0]:.2f}%", f"IS {rf['USD SOFR']['IS'][0]:.2f}  OOS {rf['USD SOFR']['OOS'][0]:.2f}"),
                      tile("STUDY WINDOW", f"{R['n_is']} / {R['n_oos']} days", f"{R['start']} → {R['end']}")], className="tiles"),
            card("STRATEGY MONITOR", table(d, ("IS bp", "IS Sharpe", "IS t", "OOS bp", "OOS Sharpe", "OOS t")),
                 note="Parameters chosen on the first 75% only, then scored once on the last 25%. Costs included. 1 bp on one SR3 contract = USD 25. "
                      f"Deflated prob = confidence that the in-sample Sharpe beats the best of {R['n_trials']} strategies with no edge at all; 0.95 is a usual bar."),
            card("CUMULATIVE NET P&L: THE THREE BEST IN SAMPLE", graph(f), note="The in-sample leader, outright momentum, gave part of it back out of sample.")]


DD = lambda i, o, v: dcc.Dropdown(o, v, id=i, clearable=False, searchable=False)


def page_lab():
    f = lambda l, c: html.Div([html.Label(l), c], className="fld")
    return [html.Div([f("FAMILY", DD("l-fam", list(FAMILIES), "OUTRIGHT")), f("STRUCTURE", DD("l-st", list(FAMILIES["OUTRIGHT"]), "q4")),
                      f("STYLE", DD("l-kind", [{"label": v, "value": k} for k, v in KIND.items()], "MOM")),
                      f("LOOKBACK DAYS", dcc.Input(id="l-look", type="number", value=20, min=2, max=60, step=1, debounce=True)),
                      f("ENTRY Z", dcc.Input(id="l-in", type="number", value=1.5, min=.5, max=5, step=.1, debounce=True)),
                      f("EXIT Z", dcc.Input(id="l-out", type="number", value=0, min=-2, max=2, step=.1, debounce=True)),
                      f("STOP (SD)", dcc.Input(id="l-stop", type="number", value=2, min=.25, max=10, step=.25, debounce=True)),
                      f("COST ×", dcc.Input(id="l-cost", type="number", value=1, min=0, max=5, step=.25, debounce=True)),
                      f("SAMPLE", DD("l-oos", [{"label": "In-sample only", "value": "is"}, {"label": "Reveal OOS (logged)", "value": "oos"}], "is"))], className="flt"),
            dcc.Loading(html.Div(id="l-res"), color=AMBER, delay_show=300)]


def lab_run(fam, st, kind, look, ent, ext, stop, cost, scope):
    if None in (look, ent, ext, stop, cost) or st not in FAMILIES[fam]:
        return html.Div("Enter a number in every field.", className="note")
    p, ins, s0, s1 = panel()
    q = p if scope == "oos" else ins
    r = run_one(q, FAMILIES[fam][st], kind, int(look), ent, ext, Costs(mult=cost), stop_sd=stop, first_day=s0, name=st)
    if scope == "oos":
        with open(OUT / "oos_log.csv", "a") as h:
            h.write(f"{datetime.now():%Y-%m-%d %H:%M},{fam},{st},{kind},{look},{ent},{ext},{stop},{cost}\n")
    pnl, tr, d = r["pnl"], r["trades"], q.days
    a = summary(pnl[s0:s1], tr[tr.i_in // 48 < s1])
    rows = [("In sample", a)] + ([("Out of sample", summary(pnl[s1:], tr[tr.i_in // 48 >= s1]))] if scope == "oos" else [])
    m = pd.DataFrame([{"Sample": n, "Net bp": x["net_bp"], "Net USD": round(25 * x["net_bp"]), "Sharpe": x["sharpe"], "t-stat": x["t_stat"], "Trades": x["trades"],
                       "Win %": x["win_pct"], "Avg net bp": x["avg_net_bp"], "Gross bp": x["gross_bp"], "Cost bp": x["cost_bp"], "Profit factor": x["profit_factor"],
                       "Max DD bp": x["max_dd_bp"], "Avg days": x["avg_days"]} for n, x in rows])
    eq = np.cumsum(pnl[s0:])
    f = make_subplots(3, 1, shared_xaxes=True, row_heights=[.45, .2, .35], vertical_spacing=.05)
    f.add_scatter(x=d[s0:], y=eq, line=dict(color=S[0], width=2), name="Net P&L", hovertemplate="%{y:+.1f} bp", row=1, col=1)
    f.add_scatter(x=d[s0:], y=eq - np.maximum.accumulate(np.maximum(eq, 0)), line=dict(color=BAD, width=1.5), name="Drawdown", hovertemplate="%{y:.1f} bp", row=2, col=1)
    f.add_scatter(x=d[s0:], y=r["z"][47::48][s0:], line=dict(color=S[2], width=1.5), name="z-score at close", hovertemplate="%{y:.2f}", row=3, col=1)
    for y in (ent, -ent):
        f.add_hline(y=y, line=dict(color=DIM, width=1), row=3, col=1)
    style(f, 560)
    for i, t in enumerate(("net bp", "drawdown bp", "z-score"), 1):
        f.update_yaxes(title_text=t, row=i, col=1)
    if scope == "oos":
        oos_mark(f)
    t = tr.tail(12).iloc[::-1]
    t = pd.DataFrame({"Entered (CT)": q.ts[t.i_in].tz_convert("America/Chicago").strftime("%Y-%m-%d %H:%M"), "Exited (CT)": q.ts[t.i_out].tz_convert("America/Chicago").strftime("%Y-%m-%d %H:%M"),
                      "Side": np.where(t.side > 0, "Long", "Short"), "In (bp)": t.px_in.round(2).values, "Out (bp)": t.px_out.round(2).values, "Cost": t.cost.round(2).values,
                      "Net bp": t.net.round(2).values, "Exit reason": t.why.values})
    return [card(f"{st} · {KIND[kind].upper()}", table(m, ("Net bp", "Net USD", "Sharpe", "t-stat", "Avg net bp", "Gross bp"))), card("EQUITY, DRAWDOWN, SIGNAL", graph(f)),
            card("LAST 12 TRADES", table(t, ("Net bp",)))]


def page_macro():
    cv, rc = pd.read_parquet(OUT / "curve.parquet"), pd.read_parquet(OUT / "rollcorr.parquet")
    f = go.Figure()
    for c, k in zip(S, ("3M", "12M", "24M")):
        f.add_scatter(x=cv.index, y=cv[k], name=f"{k} forward", line=dict(color=c, width=2), hovertemplate="%{y:.2f}%")
    oos_mark(style(f, 320, "implied 3M SOFR, %"))
    g = go.Figure()
    for c, k in zip(S, rc):
        g.add_scatter(x=rc.index, y=rc[k], name=k, line=dict(color=c, width=2), hovertemplate="%{y:+.2f}")
    oos_mark(style(g, 320, "60-day correlation"))

    def heat(k):
        c = pd.DataFrame(A[k])
        h = go.Figure(go.Heatmap(z=c.values, x=c.columns, y=c.index, zmin=-1, zmax=1, xgap=2, ygap=2, showscale=False, texttemplate="%{z:.2f}", textfont=dict(color=INK, size=10),
                                 colorscale=[[0, "#a83435"], [.5, "#383838"], [1, "#1b64be"]], hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
        style(h, 330)
        h.update_layout(hovermode="closest", margin=dict(l=90, b=70))
        h.update_yaxes(autorange="reversed")
        return h
    pr = pd.DataFrame(A["predict"]).rename(columns=dict(target="Target (open→close)", predictor="Predictor", beta="Beta", t_IS="t in sample", R2_IS_pct="R² IS %", R2_OOS_pct="R² OOS %"))
    fo = pd.DataFrame(A["fomc"]).T.reset_index().set_axis(["Contract", "FOMC day bp", "Other days bp", "Day before bp"], axis=1)
    mr = pd.DataFrame(A["mean_reversion"]).T.reset_index().set_axis(["Series", "ADF t", "Half-life days", "Stationary at 5%"], axis=1)
    mr["Stationary at 5%"] = np.where(mr["Stationary at 5%"].astype(bool), "Yes", "No")
    mr[["ADF t", "Half-life days"]] = mr[["ADF t", "Half-life days"]].astype(float)
    return [grid(card("SOFR FORWARD CURVE, CONSTANT MATURITY", graph(f)), card("ROLLING CORRELATION, YIELD CHANGES vs DOLLAR INDEX", graph(g), note="A positive number means the dollar rises with US yields.")),
            grid(card("DAILY CORRELATION: IN SAMPLE", graph(heat("corr_is"))), card("DAILY CORRELATION: OUT OF SAMPLE", graph(heat("corr_oos")))),
            grid(card("DOES YESTERDAY'S MOVE PREDICT TODAY'S SOFR?", table(pr, ("t in sample", "R² OOS %")), note="Correlation above is same-day. This is the tradeable version: yesterday's move against today's open-to-close."),
                 html.Div([card("IS THE CURVE MEAN-REVERTING? (IN SAMPLE)", table(mr)), card("AVERAGE ABSOLUTE MOVE AROUND FOMC", table(fo))]))]


def page_risk():
    v = pd.read_parquet(OUT / "var.parquet")
    f = go.Figure()
    f.add_bar(x=v.index, y=v.pnl, name="Daily P&L", marker=dict(color="#5a5a5a", line_width=0), hovertemplate="%{y:+.1f} bp")
    for c, k in zip(S, ("Historical 250d", "EWMA 0.94", "GARCH(1,1)")):
        f.add_scatter(x=v.index, y=-v[k], name=k, line=dict(color=c, width=2), hovertemplate="%{y:.1f} bp")
    oos_mark(style(f, 380, "bp, long 1 lot of q4"))
    t = pd.DataFrame(A["var"])
    t["level"] = (t.level * 100).astype(int).astype(str) + "%"
    t["ok"] = np.where((t.kupiec_p > .05) & (t.indep_p > .05), "✓ pass", "✗ reject")
    t.columns = ["Model", "Level", "Avg VaR bp", "Avg VaR USD", "Breaches", "Expected", "Kupiec p", "Independence p", "ES realised bp", "Verdict"]
    st = pd.DataFrame(A["stress"]).set_axis(["Date", "q2 bp", "q4 bp", "q8 bp", "Long q4 P&L USD"], axis=1)
    m = pd.DataFrame(A["strategy_mc"]).T.reset_index()
    m.columns = ["Strategy", "Expected OOS bp", "5th pct", "95th pct", "Realised bp", "Realised percentile", "P(loss) %", "95% worst DD bp"]
    return [card("99% ONE-DAY VaR AGAINST REALISED P&L", graph(f)),
            grid(card("VaR BACKTEST", table(t), note="Kupiec: right number of breaches? Independence (Christoffersen): do they cluster? Reject below 0.05."),
                 card("LARGEST CURVE SHOCKS IN THE SAMPLE (YIELD CHANGE)", table(st, ("q2 bp", "q4 bp", "q8 bp", "Long q4 P&L USD")))),
            card("STRATEGY MONTE CARLO: WHAT IN-SAMPLE RESULTS PREDICTED FOR OOS", table(m, ("Expected OOS bp", "5th pct", "95th pct", "Realised bp")),
                 note="5,000 block-bootstrap paths of in-sample daily P&L over the out-of-sample length.")]


def page_sim():
    z = np.load(OUT / "mc.npz")
    n, dt = int(z["n_is"]), pd.to_datetime(z["dates"])
    figs = []
    for k in ("Vasicek", "CIR", "Random_walk", "Bootstrap"):
        q, x = z[k], dt[n:]
        f = go.Figure()
        f.add_scatter(x=x, y=q[4], line_width=0, showlegend=False, hoverinfo="skip")
        f.add_scatter(x=x, y=q[0], fill="tonexty", fillcolor="rgba(51,140,237,.18)", line_width=0, name="90% band", hoverinfo="skip")
        f.add_scatter(x=x, y=q[3], line_width=0, showlegend=False, hoverinfo="skip")
        f.add_scatter(x=x, y=q[1], fill="tonexty", fillcolor="rgba(51,140,237,.30)", line_width=0, name="50% band", hoverinfo="skip")
        f.add_scatter(x=x, y=q[2], line=dict(color=S[0], width=2), name="Model median", hovertemplate="%{y:.2f}%")
        f.add_scatter(x=dt[n - 250:], y=z["hist"][n - 250:], line=dict(color=S[1], width=2), name="Realised", hovertemplate="%{y:.2f}%")
        oos_mark(style(f, 300, "12M forward rate, %"))
        f.update_yaxes(range=[0, 7])
        figs.append(card(k.replace("_", " ").upper(), graph(f)))
    mc = pd.DataFrame(A["models"]["mc"]).T.reset_index().set_axis(["Model", "Median end %", "5th pct %", "95th pct %", "Realised end %", "Realised percentile", "Days inside 90% band, %"], axis=1)
    v, c = A["models"]["vasicek"], A["models"]["cir"]
    return [card("STOCHASTIC MODELS OF THE 12M FORWARD: CALIBRATED IN SAMPLE, JUDGED OUT OF SAMPLE", table(mc),
                 note=f"Vasicek: speed {v['speed']}, long-run mean {v['mean']}%, half-life {v['half_life_days']:.0f} days, vol {v['vol_bp']:.0f} bp/yr. "
                      f"CIR: speed {c['speed']}, mean {c['mean']}%, sigma {c['sigma']}. 10,000 paths each. One realised path is weak evidence: it can reject a model, not prove one."),
            grid(*figs[:2]), grid(*figs[2:])]


def page_bias():
    o = pd.read_csv(OUT / "old_notebook_audit.csv").sort_values("net_ticks", ascending=False)
    f = go.Figure()
    f.add_bar(x=o.structure, y=o.net_ticks, name="Reported by the old notebook", marker_color=S[0], hovertemplate="%{y:+.0f} ticks")
    f.add_bar(x=o.structure, y=o.net_ex_roll, name="Without contract-roll jumps", marker_color=S[1], hovertemplate="%{y:+.0f} ticks")
    style(f, 380, "net ticks").update_layout(bargap=.3, bargroupgap=.1, margin_b=90)
    k = [f"{b['family']} {b['kind']}" for b in R["best"]]
    g = go.Figure()
    g.add_bar(x=k, y=[b["leak"][0] for b in R["best"]], name="Fill on the signal's own bar (biased)", marker_color=S[0], hovertemplate="%{y:+.2f}")
    g.add_bar(x=k, y=[b["is"]["sharpe"] for b in R["best"]], name="Fill on the next real print (honest)", marker_color=S[1], hovertemplate="%{y:+.2f}")
    style(g, 340, "in-sample Sharpe").update_layout(bargap=.3, bargroupgap=.1, margin_b=70)
    cs = pd.DataFrame([{"Strategy": f"{b['family']} {b['kind']}", **{f"{c} {w}": b["cost_sens"][c][i] for c in ("0x", "0.5x") for i, w in enumerate(("IS", "OOS"))},
                        "1x IS": b["is"]["sharpe"], "1x OOS": b["oos"]["sharpe"], **{f"{c} {w}": b["cost_sens"][c][i] for c in ("2x", "legged") for i, w in enumerate(("IS", "OOS"))}} for b in R["best"]])
    return [html.Div([tile("OLD BACK-MONTH SRA P&L", f"{o.net_ticks.sum():+,.0f} ticks", "24 structures, as reported"),
                      tile("EARNED ON ROLL BARS", f"{o.roll_ticks.sum():+,.0f} ticks", f"{o.rolls_held_through.sum()} rolls held through"),
                      tile("REAL PRICE MOVES ONLY", f"{o.net_ex_roll.sum():+,.0f} ticks", "nothing was left", "neg")], className="tiles"),
            card("OLD NOTEBOOK: PROFIT CAME FROM CONTRACT ROLLS", graph(f), note="A continuation series jumps when the contract behind it changes. Nobody can trade that jump."),
            card("WHAT SAME-BAR FILLS WOULD HAVE CLAIMED", graph(g)),
            card("SHARPE UNDER DIFFERENT COSTS", table(cs, tuple(cs.columns[1:])),
                 note="The entry filter needs an expected move of twice the round-trip cost, so changing costs also changes which trades are taken. Legged = cross the spread on every leg.")]


PAGES = {"HOME": ("Overview", page_home), "LAB": ("Strategy lab", page_lab), "MACRO": ("Curve & macro", page_macro), "RISK": ("Risk", page_risk),
         "SIM": ("Simulation", page_sim), "BIAS": ("Bias audit", page_bias)}

CSS = """
*{box-sizing:border-box} body{margin:0;background:#000;color:#efefef;font:13px/1.45 Consolas,'Cascadia Mono',monospace}
.top{display:flex;gap:14px;align-items:center;padding:8px 14px;border-bottom:1px solid #474747;flex-wrap:wrap}
.brand{background:#ffa028;color:#000;font-weight:700;padding:4px 10px} .cmd{width:230px} .cmd .dash-input-container,.cmd .dash-input-element,.cmd input{width:100%!important;background:#191919;color:#ffa028;font:inherit} .cmd input{border:1px solid #ffa028;padding:5px 8px;height:30px} html{color-scheme:dark}
.asof{color:#9c9c9c;margin-left:auto} .nav{display:flex;flex-wrap:wrap;border-bottom:1px solid #303030}
.nav button{background:none;border:0;border-right:1px solid #303030;color:#ffa028;font:inherit;padding:9px 16px;cursor:pointer} .nav button:hover,.nav button:focus-visible{background:#191919;outline:none}
.nav button.on{background:#ffa028;color:#000;font-weight:700} #page{padding:12px 14px;max-width:1700px;margin:auto}
.card{background:#0b0b0b;border:1px solid #303030;margin-bottom:12px;min-width:0} .ct{color:#ffa028;padding:7px 12px;border-bottom:1px solid #303030;font-weight:700} .card p{padding:4px 12px}
.note{color:#9c9c9c;padding:8px 12px;max-width:110ch} .g{display:grid;gap:0 12px} .g2{grid-template-columns:repeat(2,minmax(0,1fr))} @media(max-width:1000px){.g2{grid-template-columns:minmax(0,1fr)}}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-bottom:12px} .tile{background:#0b0b0b;border:1px solid #303030;padding:10px 12px}
.tk{color:#ffa028;font-size:11px} .tv{font-size:24px;margin:2px 0} .ts{color:#9c9c9c;font-size:12px}
.tw{overflow-x:auto} table{border-collapse:collapse;width:100%} th{color:#9c9c9c;font-weight:400;text-align:left;padding:6px 10px;border-bottom:1px solid #474747;white-space:nowrap} td{padding:5px 10px;border-bottom:1px solid #1c1c1c;white-space:nowrap}
.n{text-align:right;font-variant-numeric:tabular-nums} .pos{color:#53c556} .neg{color:#eb6263} tbody tr:hover{background:#191919}
.flt{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:10px;padding:10px 12px;background:#0b0b0b;border:1px solid #303030;margin-bottom:12px} .fld label{display:block;color:#ffa028;font-size:11px;margin-bottom:3px}
:root{--Dash-Fill-Inverse-Strong:#191919;--Dash-Text-Primary:#efefef;--Dash-Text-Strong:#efefef;--Dash-Text-Weak:#9c9c9c;--Dash-Stroke-Strong:#474747;--Dash-Stroke-Weak:#303030;--Dash-Fill-Interactive-Strong:#ffa028;--Dash-Fill-Interactive-Weak:#3a2a10;--Dash-Fill-Primary-Hover:#303030;--Dash-Fill-Primary-Active:#303030;--Dash-Fill-Disabled:#303030}
.fld .dash-dropdown{width:100%}
"""

app = Dash(__name__, title="STIR terminal", suppress_callback_exceptions=True)
app.index_string = app.index_string.replace("</head>", f"<style>{CSS}</style></head>")
app.layout = html.Div([
    html.Div([html.Span("STIR TERMINAL", className="brand"), html.Div(dcc.Input(id="cmd", placeholder="LAB, RISK… then Enter", debounce=True, autoComplete="off"), className="cmd"),
              html.Span(f"3M SOFR · 10-min data to {R['end']} · OOS from {R['oos']}", className="asof")], className="top"),
    html.Div([html.Button(f"{k}  {v[0]}", id=f"n-{k}", n_clicks=0) for k, v in PAGES.items()], className="nav"), html.Div(id="page")])


@app.callback(Output("page", "children"), *[Output(f"n-{k}", "className") for k in PAGES], Input("cmd", "value"), *[Input(f"n-{k}", "n_clicks") for k in PAGES])
def show(cmd, *_):
    t = ctx.triggered_id or "n-HOME"
    k = (cmd or "").strip().upper().replace("GO", "").strip() if t == "cmd" else t[2:]
    k = next((x for x in PAGES if x.startswith(k)), "HOME") if k else "HOME"
    return PAGES[k][1](), *["on" if x == k else "" for x in PAGES]


@app.callback(Output("l-st", "options"), Output("l-st", "value"), Input("l-fam", "value"), State("l-st", "value"))
def structures(f, cur):
    o = list(FAMILIES[f])
    return o, cur if cur in o else o[min(3, len(o) - 1)]


@app.callback(Output("l-res", "children"), *[Input(f"l-{k}", "value") for k in ("fam", "st", "kind", "look", "in", "out", "stop", "cost", "oos")])
def lab(*a):
    return lab_run(*a)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=False)
