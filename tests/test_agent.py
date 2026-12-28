import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic_fmcg.agent import Planner, State, Tools
from agentic_fmcg.forecast import ForecastTool, features, to_panel
from agentic_fmcg.inventory import plan_orders
from agentic_fmcg.llm import LLMAgent


def econ(n):
    return {"h": np.full(n, .02), "p": np.full(n, 1.), "urgent": np.full(n, .4), "K": 5., "moq": np.full(n, 10.), "capacity": 1e6, "avg": np.full(n, 1000.), "late": np.zeros(n)}


@pytest.fixture(scope="module")
def panel():
    r, rows = np.random.default_rng(1), []
    for i in range(6):
        promo = r.random(150) < 0.15
        for w in range(150):
            rows.append((f"Soap {i}", w + 1, pd.Timestamp("2023-01-02") + pd.Timedelta(weeks=w), 1000 * (i + 1) * (4 if promo[w] else 1) * r.normal(1, .08),
                         7. if promo[w] else 10., .9 if promo[w] else 0., 25.))
    return to_panel(pd.DataFrame(rows, columns=["item", "week", "date", "units", "price", "promo", "margin"]))


@pytest.fixture(scope="module")
def tool(panel):
    return ForecastTool(panel).fit(130)


def state(panel, t=130, stock=None):
    n = 6
    x, p = panel["promo"].to_numpy(float).copy(), panel["price"].to_numpy(float).copy()
    x[:, t:], p[:, t:] = 0, 10
    return State(t, np.arange(1, 7) * 1500. if stock is None else stock, np.zeros((n, 6)), x, p)


def test_forecast_never_uses_the_future(panel):
    a = features(panel, 100)
    q = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in panel.items()}
    q["units"].iloc[:, 100:] = 1e9
    pd.testing.assert_frame_equal(a.drop(columns="y"), features(q, 100).drop(columns="y"))


def test_forecast_learns_promotions(panel, tool):
    st = state(panel)
    low = tool.predict(130, st.promo_plan, st.price_plan)["mean"].iloc[0]
    st.promo_plan[0, 130], st.price_plan[0, 130] = .9, 7
    assert tool.predict(130, st.promo_plan, st.price_plan)["mean"].iloc[0] > 2.5 * low


def test_order_lands_after_lead_time_so_only_urgent_helps_this_week():
    """Stock 2,500, demand 3,200, one week lead time: a normal order cannot prevent the 700 shortage."""
    d = np.full((1, 4), 3200.)
    k = dict(h=np.array([.02]), p=np.array([1.]), s=np.array([.25]), K=5., moq=np.array([500.]), capacity=1e6)
    a = plan_orders(np.array([2500.]), np.zeros((1, 4)), d, np.full((1, 4), 800.), **k)
    b = plan_orders(np.array([2500.]), np.zeros((1, 4)), d, np.full((1, 4), 800.), expedite_cost=np.array([.2]), **k)
    assert a["unmet"][0, 0] == pytest.approx(700, abs=1) and b["unmet"][0, 0] == pytest.approx(0, abs=1) and b["expedite"][0] >= 700


def test_late_deliveries_make_the_plan_arrive_a_week_early(tool):
    e = econ(6)
    fc = {"mean": np.tile([100., 100, 900, 100], (6, 1)), "p10": np.zeros((6, 4)), "p90": np.zeros((6, 4))}
    assert Tools(tool, e).safety(fc)[0, 1] == 0
    assert Tools(tool, {**e, "late": np.full(6, .1)}).safety(fc)[0, 1] == 900


def test_urgent_delivery_does_not_refill_the_whole_safety_stock(panel, tool):
    T = Tools(tool, econ(6), kappa=1, floor=8)
    st = state(panel, stock=np.arange(1, 7) * 900.)
    r = Planner(T).run_week(st)
    assert (r["urgent"] < 0.6 * r["forecast"]["mean"][:, 0]).all() and r["orders"].min() > 0


def test_minimum_order_and_capacity():
    d = np.full((3, 5), 100.)
    r = plan_orders(np.full(3, 100.), np.zeros((3, 5)), d, np.full((3, 5), 50.), np.full(3, .01), np.ones(3), np.full(3, .2), 1., np.full(3, 150.), 400.)
    q = r["orders"]
    assert ((q == 0) | (q >= 149)).all() and (r["stock"].sum(axis=0) <= 401).all()


def test_planner_reacts_to_late_news(panel, tool):
    T = Tools(tool, econ(6))
    quiet = Planner(T).run_week(state(panel), explain=True)
    st = state(panel)
    st.news = [{"type": "promotion", "item": 0, "weeks": {130: (.9, 7.)}, "text": "Soap 0: promotion starts this week"}]
    r = Planner(T).run_week(st, explain=True)
    assert r["urgent"][0] > 1000 and quiet["urgent"][0] == 0
    assert [a for a, _ in r["trace"]] == ["check_risk", "read_news", "reforecast", "compare", "recommend"]


class Script:
    """Stands in for the language model: returns the prepared replies in order."""
    def __init__(self, *replies):
        self.replies, self.messages, self.sent = list(replies), self, []

    def create(self, **k):
        self.sent.append([*k["messages"]])
        return self.replies.pop(0)


use = lambda name, **a: NS(stop_reason="tool_use", content=[NS(type="tool_use", id="1", name=name, input=a)])
say = lambda t: NS(stop_reason="end_turn", content=[NS(type="text", text=t)])


def test_llm_uses_tools_and_cannot_invent_numbers(panel, tool):
    s = Script(use("check_risk"), use("set_promotion", item="Soap 0", start_in_weeks=0, length_weeks=1, discount_percent=30), use("compare_options", item="Soap 0"),
               say("Order 987654 units."), say("I recommend an urgent delivery. Please approve."))
    a = LLMAgent(Tools(tool, econ(6)), state(panel), client=s)
    assert a.ask("Soap 0 is on promotion this week, 30% off.") == "I recommend an urgent delivery. Please approve."
    assert [n for n, *_ in a.trace] == ["check_risk", "set_promotion", "compare_options"] and a.trace[2][2]["with_urgent"]["urgent"] > 0


def test_llm_gets_an_error_for_an_unclear_item(panel, tool):
    s = Script(use("compare_options", item="Soap"), say("Which soap do you mean?"))
    a = LLMAgent(Tools(tool, econ(6)), state(panel), client=s)
    assert a.ask("Soap is late") == "Which soap do you mean?" and s.sent[1][-1]["content"][0]["is_error"]
