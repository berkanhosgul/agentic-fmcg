"""The planning agent's tools and its weekly routine.

The tools do every calculation. The routine decides which tool runs when, and writes a trace of each step:
    1 check_risk    which items may run out this week?
    2 read_news     has anything changed since the plan (late promotion, late delivery)?
    3 reforecast    only if the news changes the demand picture
    4 compare       normal order only, or also an urgent delivery? Both are costed by the optimiser
    5 recommend     one line per item for the planner to approve or reject

`Planner` is this routine written as plain rules, so that a test gives the same answer every time.
`llm.py` lets a language model drive the same tools and read news written in free text.
"""
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

from .inventory import plan_orders


@dataclass
class State:
    """What is known on Monday morning of week t."""
    t: int
    stock: np.ndarray
    arriving: np.ndarray  # item x week, open orders
    promo_plan: np.ndarray  # item x week, planned promotion depth
    price_plan: np.ndarray
    news: list = field(default_factory=list)  # [{"type": "promotion", "item": i, "weeks": {w: (depth, price)}, "text": "..."}]


class Tools:
    def __init__(self, forecaster, econ, kappa=1.0, floor=0.0, horizon=4):
        self.F, self.e, self.kappa, self.floor, self.H = forecaster, econ, kappa, floor, horizon
        self.names = list(forecaster.P["units"].index)

    def forecast(self, st):
        f = self.F.predict(st.t, st.promo_plan, st.price_plan)
        g = lambda c: f.pivot(index="item", columns="h", values=c).to_numpy()
        return {k: g(k)[:, :self.H] for k in ("mean", "p10", "p90")}

    def safety(self, fc):
        """Three reasons to hold more than the expected demand:
        forecast error (kappa), promotions missing from the calendar (floor, in average weeks), and late deliveries:
        if a late order costs more than holding the goods one week longer, next week's demand should already be in stock."""
        sd = (fc["p90"] - fc["p10"]) / 2.56
        nxt = lambda a: np.c_[a[:, 1:], a[:, -1:]]
        early = (self.e["late"] * self.e["p"] > self.e["h"])[:, None]
        ss = self.kappa * np.sqrt(sd ** 2 + nxt(sd) ** 2) / np.sqrt(2) + self.floor * self.e["avg"][:, None] + early * nxt(fc["mean"])
        # This week only an urgent delivery can help, and it is expensive. So this week's buffer is what a newsvendor would pay for.
        z = np.array([NormalDist().inv_cdf(min(0.99, max(0.01, 1 - u / p))) for u, p in zip(self.e["urgent"], self.e["p"])])
        ss[:, 0] = np.maximum(0, z) * (fc["p90"][:, 0] - fc["mean"][:, 0]).clip(0) / 1.28
        return ss

    def check_risk(self, st, fc):
        have = st.stock + st.arriving[:, 0]
        z = np.divide(have - fc["mean"][:, 0], np.maximum((fc["p90"][:, 0] - fc["p10"][:, 0]) / 2.56, 1e-9))
        return [{"item": i, "name": self.names[i], "stock": float(have[i]), "expected": float(fc["mean"][i, 0]), "high": float(fc["p90"][i, 0]),
                 "short": float(max(0, fc["mean"][i, 0] - have[i])), "level": "will run out" if z[i] < 0 else "may run out"}
                for i in np.where(have < fc["p90"][:, 0])[0]]

    def apply_news(self, st):
        used = []
        for n in st.news:
            if n["type"] == "promotion":
                for w, (depth, price) in n["weeks"].items():
                    st.promo_plan[n["item"], w], st.price_plan[n["item"], w] = depth, price
                used.append(n)
        return used

    def optimise(self, st, fc, urgent):
        e, h = self.e, fc["mean"].shape[1]
        return plan_orders(st.stock, st.arriving[:, :h], fc["mean"], self.safety(fc), e["h"], e["p"], e["p"] * 0.25, e["K"], e["moq"],
                           e["capacity"], e["urgent"] if urgent else None)


class Planner:
    def __init__(self, tools):
        self.T = tools

    def run_week(self, st, explain=False):
        T, log = self.T, []
        fc = T.forecast(st)
        risk = T.check_risk(st, fc)
        log.append(("check_risk", f"{len(risk)} items may run out this week"))
        news = T.apply_news(st)
        if news:
            log.append(("read_news", "; ".join(n["text"] for n in news)))
            before = fc
            fc = T.forecast(st)
            i = [n["item"] for n in news]
            log.append(("reforecast", "; ".join(f"{T.names[k]}: {before['mean'][k, 0]:,.0f} -> {fc['mean'][k, 0]:,.0f}" for k in i)))
            risk = T.check_risk(st, fc)
        best = T.optimise(st, fc, urgent=True)
        rec = {"orders": best["orders"][:, 0], "urgent": best["expedite"], "forecast": fc, "risk": risk, "cost": best["cost"]}
        if explain:
            normal = T.optimise(st, fc, urgent=False)
            rec["cost_normal_only"] = normal["cost"]
            log.append(("compare", f"normal order only: {normal['cost']:,.0f}; with urgent delivery: {best['cost']:,.0f}"))
        log.append(("recommend", f"{int((rec['orders'] > 0).sum())} normal orders, {int((rec['urgent'] > 0).sum())} urgent deliveries, waiting for approval"))
        rec["trace"] = log
        return rec
