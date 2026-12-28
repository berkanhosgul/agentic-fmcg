"""Pilot: five ways of planning on the same real demand, one unseen year.

The demand, prices and promotions are real. Stock, lead time, costs and disruptions are NOT in the data. They are assumptions, listed in ASSUME.
Every system is tuned on the year before the test, and only on that year.

python pilots/run_pilot.py detergent
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic_fmcg.agent import Planner, State, Tools
from agentic_fmcg.forecast import H, ForecastTool, moving_average, promo_uplift_rule, to_panel, wape

warnings.filterwarnings("ignore")
ASSUME = {"holding_cost_per_year": 0.25, "urgent_extra_cost": 0.10, "late_order_chance": 0.10, "promo_missing_from_calendar": 0.25,
          "lead_time_weeks": 1, "capacity_weeks": 10, "lost_sale_multiple": 3.0, "order_cost_share": 0.005}
SYSTEMS = ("A", "A2", "B", "B_alarm", "C")
_S = [(k, f) for k in (1, 2.5) for f in (0, 2, 4, 6, 8)]  # safety factor on the forecast range, extra weeks of average demand
GRID = {"A": (2, 3, 4, 5, 6, 8, 10, 12, 15), "A2": (0.5, 1, 2, 4, 6, 8, 12, 16, 20), "B": _S, "B_alarm": _S, "C": _S}


class Pilot:
    def __init__(self, path, assume=None):
        self.a = {**ASSUME, **(assume or {})}
        self.P = to_panel(pd.read_parquet(path))
        self.U, self.X, self.PR = (self.P[k].to_numpy(float) for k in ("units", "promo", "price"))
        self.n, self.T = self.U.shape
        self.hot = np.nanmedian(self.X) + 0.3 if np.nanmedian(self.X) < 0.5 else np.inf
        self.models = {}

    def model(self, t, start):
        s = start + (t - start) // 13 * 13
        if s not in self.models:
            self.models[s] = ForecastTool(self.P)
            self.models[s]._cache = next(iter(self.models.values()))._cache
            self.models[s].fit(s)
        return self.models[s]

    def econ(self, t0):
        price = np.nanmean(self.PR[:, t0 - 26:t0], axis=1)
        m = self.P["margin"].to_numpy() / 100
        value, wk = price * (1 - m), np.nanmean(self.U[:, t0 - 52:t0], axis=1)
        return {"h": value * self.a["holding_cost_per_year"] / 52, "p": price * m * self.a["lost_sale_multiple"], "urgent": value * self.a["urgent_extra_cost"],
                "K": float((price * wk).mean() * self.a["order_cost_share"]), "moq": np.round(wk * 0.1) + 1, "capacity": float(wk.sum() * self.a["capacity_weeks"]), "wk": wk, "avg": wk, "late": np.full(self.n, self.a["late_order_chance"])}

    def scenario(self, t0, t1, seed):
        """Which promotions were missing from the calendar, and which weeks' orders arrive a week late."""
        r = np.random.default_rng(seed)
        hidden = []
        for i in range(self.n):
            w = t0
            while w < t1:
                if self.X[i, w] > self.hot and self.X[i, w - 1] <= self.hot:
                    e = w
                    while e + 1 < self.T and self.X[i, e + 1] > self.hot:
                        e += 1
                    if r.random() < self.a["promo_missing_from_calendar"]:
                        hidden.append((i, w, e))
                    w = e
                w += 1
        return hidden, r.random((self.n, self.T + 2)) < self.a["late_order_chance"]

    def calendar(self, hidden, t, same_week):
        x, p = self.X.copy(), self.PR.copy()
        news = []
        for i, w, e in hidden:
            if t < w or (t == w and not same_week):
                x[i, w:e + 1], p[i, w:e + 1] = self.X[i, w - 1], self.PR[i, w - 1]
            if t == w:
                news.append((i, w, e))
        return x, p, news

    def run(self, system, par, t0, t1, seed, keep=False):
        ec, (hidden, late) = self.econ(t0), self.scenario(t0, t1, seed)
        stock = 3 * ec["wk"]
        open_ = np.zeros((self.n, self.T + H + 3))
        m = dict(sold=0.0, demand=0.0, hold=0.0, lost=0.0, order=0.0, urgent=0.0, urgent_units=0.0, stock_value=0.0, sales_value=0.0, empty=0, cells=0)
        price = np.nanmean(self.PR[:, t0 - 26:t0], axis=1)
        value = price * (1 - self.P["margin"].to_numpy() / 100)
        trace = []
        for t in range(t0, t1):
            stock = stock + open_[:, t]
            open_[:, t] = 0
            arriving = open_[:, t:t + H].copy()
            x, p, news = self.calendar(hidden, t, same_week=False)
            left = min(4, self.T - t)
            urgent = np.zeros(self.n)
            if system == "A":
                ma = moving_average(self.P, t)[:, 0]
                q = np.maximum(0, par * ma - stock - arriving.sum(1))
            elif system == "A2":
                f = promo_uplift_rule(self.P, t, x)
                base = np.nanmedian(np.where(self.X[:, t - 26:t] <= self.hot, self.U[:, t - 26:t], np.nan), axis=1)
                q = np.maximum(0, np.nansum(f[:, :2], axis=1) + par * base - stock - arriving.sum(1))
            else:
                tools = Tools(self.model(t, t0), ec, *par)
                st = State(t, stock, arriving[:, :left], x, p)
                if system == "C":
                    st.news = [{"type": "promotion", "item": i, "weeks": {k: (self.X[i, k], self.PR[i, k]) for k in range(w, e + 1)},
                                "text": f"{tools.names[i]}: promotion starts this week, not in the calendar"} for i, w, e in news]
                    r = Planner(tools).run_week(st, explain=keep)
                    q, urgent = r["orders"], r["urgent"]
                    if keep:
                        trace.append({"t": t, "stock": stock.copy(), "rec": r, "news": news})
                else:
                    fc = tools.forecast(st)
                    q = tools.optimise(st, fc, urgent=False)["orders"][:, 0]
                    if system == "B_alarm":
                        urgent = np.round(np.maximum(0, fc["mean"][:, 0] - stock))
            q = np.where(q > 0, np.maximum(q, ec["moq"]), 0)
            open_[np.arange(self.n), t + 1 + late[:, t]] += q
            stock = stock + urgent
            d = np.where(np.isnan(self.U[:, t]), 0, self.U[:, t])
            s = np.minimum(stock, d)
            stock = stock - s
            m["sold"] += s @ price
            m["demand"] += d @ price
            m["hold"] += stock @ ec["h"]
            m["lost"] += (d - s) @ ec["p"]
            m["order"] += ec["K"] * (q > 0).sum()
            m["urgent"] += urgent @ ec["urgent"]
            m["urgent_units"] += urgent.sum()
            m["stock_value"] += stock @ value
            m["sales_value"] += d @ value
            m["empty"] += int(((d - s) > 0.02 * d).sum())
            m["cells"] += self.n
        out = {"fill": m["sold"] / m["demand"], "stock_weeks": m["stock_value"] / m["sales_value"], "stockout_weeks": m["empty"] / m["cells"],
               "cost": (m["hold"] + m["lost"] + m["order"] + m["urgent"]) / m["demand"], "hold": m["hold"] / m["demand"], "lost": m["lost"] / m["demand"],
               "ordering": m["order"] / m["demand"], "urgent": m["urgent"] / m["demand"]}
        return (out, trace) if keep else out


def forecasts(pl, t0, t1):
    rows = []
    for t in range(t0, t1):
        r = pl.model(t, t0).predict(t)
        r["ma"] = moving_average(pl.P, t)[r["item"], r["h"]]
        r["uplift"] = promo_uplift_rule(pl.P, t)[r["item"], r["h"]]
        rows.append(r)
    r = pd.concat(rows)
    r = r[r["y"].notna() & r["h"].isin([0, 1])]
    e = lambda g: {"moving_average": wape(g["y"], g["ma"]), "promo_rule": wape(g["y"], g["uplift"]), "model": wape(g["y"], g["mean"])}
    hot = r["promo"] > pl.hot
    return {"all": e(r), "promo_weeks": e(r[hot]) if hot.any() else None, "normal_weeks": e(r[~hot]),
            "range_hit": float(((r["y"] >= r["p10"]) & (r["y"] <= r["p90"])).mean()), "promo_share_of_units": float(r[hot]["y"].sum() / r["y"].sum()),
            "items_better_than_rule": int(sum(wape(g["y"], g["mean"]) < wape(g["y"], g["uplift"]) for _, g in r.groupby("item"))), "items": pl.n}


def main(kind, seeds=10, assume=None, tag="", tune_seeds=2):
    t_ = time.time()
    pl = Pilot(f"data_{kind}.parquet", assume)
    T = pl.T
    best = {}
    for s in SYSTEMS:
        best[s] = min(GRID[s], key=lambda g: np.mean([pl.run(s, g, T - 104, T - 52, 100 + k)["cost"] for k in range(tune_seeds)]))
    pl.models = {}
    res = {s: [pl.run(s, best[s], T - 52, T, k) for k in range(seeds)] for s in SYSTEMS}
    out = {"data": kind, "assumptions": pl.a, "items": pl.n, "test_weeks": 52, "seeds": seeds, "setting": best,
           "forecast_error": forecasts(pl, T - 52, T),
           "systems": {s: {k: float(np.mean([r[k] for r in v])) for k in v[0]} for s, v in res.items()},
           "C_beats": {o: int(sum(c["cost"] < x["cost"] for c, x in zip(res["C"], res[o]))) for o in SYSTEMS if o != "C"}}
    Path("results").mkdir(exist_ok=True)
    Path(f"results/pilot_{kind}{tag}.json").write_text(json.dumps(out, indent=1))
    print(kind, tag, round(time.time() - t_), "s", best, "C beats", out["C_beats"])
    print(json.dumps(out["forecast_error"]))
    print(pd.DataFrame(out["systems"]).T.round(4).to_string())
    return out


if __name__ == "__main__":
    kind = sys.argv[1]
    main(kind)
    if "--sensitivity" in sys.argv:
        for tag, a in {"_service1": {"lost_sale_multiple": 1.0}, "_service5": {"lost_sale_multiple": 5.0}, "_urgent25": {"urgent_extra_cost": 0.25}, "_calm": {"late_order_chance": 0.0, "promo_missing_from_calendar": 0.0}}.items():
            main(kind, seeds=4, assume=a, tag=tag, tune_seeds=1)
