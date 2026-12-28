"""Writes demo/data.js: one real Monday, eight items, and the model's forecast for every promotion the demo can ask about."""
import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilots"))
import run_pilot as r

SHOW = {6: "Liquid All 128 oz", 2: "Liquid All Free 128 oz", 15: "Purex liquid 128 oz", 10: "Liquid Tide 100 oz", 1: "Era liquid 100 oz", 7: "Liquid Cheer 100 oz", 17: "Ultra Yes 100 oz", 19: "Woolite liquid 32 oz"}
KAPPA, FLOOR = 1.0, 0.0  # a lean setting, so that the effect of news is easy to see; the pilots use the tuned one
pl = r.Pilot("data_detergent.parquet")
T, t0 = pl.T, pl.T - 52
t = T - 5
late = [(i, t, t + 1 if pl.X[i, t + 1] > pl.hot else t) for i in (2, 6)]
ec = pl.econ(t0)
x, p, _ = pl.calendar(late, t, same_week=False)
tools = r.Tools(pl.model(t, t0), ec, KAPPA, FLOOR)
stock = np.zeros(pl.n)
out = {"week": str(pl.P["date"].iloc[t].date()), "kappa": KAPPA, "K": round(ec["K"], 2), "items": []}
grab = lambda fc, i: [[round(float(v)) for v in fc[k][i]] for k in ("mean", "p10", "p90")]
base = tools.forecast(r.State(t, stock, np.zeros((pl.n, 4)), x, p))
for i, name in SHOW.items():
    stock[i] = 50 * round(base["mean"][i, :2].sum() / 50)  # assumption: about two weeks of planned demand
    ref = float(np.nanmedian(p[i, t - 26:t]))
    sc = {}
    for s in range(4):
        for L in (1, 2, 3):
            for d in (0, 10, 20, 30, 40):
                a, b = x.copy(), p.copy()
                a[i, s + t:min(t + s + L, T)], b[i, s + t:min(t + s + L, T)] = (0.9 if d else 0), ref * (1 - d / 100)
                sc[f"{s}_{L}_{d}"] = grab(tools.forecast(r.State(t, stock, np.zeros((pl.n, 4)), a, b)), i)
    out["items"].append({"name": name, "stock": round(float(stock[i])), "price": round(ref, 2), "h": round(float(ec["h"][i]), 5), "p": round(float(ec["p"][i]), 3),
                         "urgent": round(float(ec["urgent"][i]), 3), "floor": round(FLOOR * float(ec["avg"][i])), "early": bool(ec["late"][i] * ec["p"][i] > ec["h"][i]), "z": round(max(0, NormalDist().inv_cdf(float(np.clip(1 - ec["urgent"][i] / ec["p"][i], .01, .99)))), 4), "moq": int(ec["moq"][i]), "plan": grab(base, i), "planned": [bool(v) for v in x[i, t:t + 4] > pl.hot],
                         "past": [None if np.isnan(v) else round(float(v)) for v in pl.U[i, t - 26:t]], "pastPromo": [bool(v) for v in pl.X[i, t - 26:t] > pl.hot],
                         "actual": round(float(pl.U[i, t])), "real_discount": round(100 * (1 - float(pl.PR[i, t]) / ref)), "sc": sc})
Path("demo/data.js").write_text("const D=" + json.dumps(out, separators=(",", ":")) + ";\n")
for v in out["items"]:
    print(v["name"].ljust(26), "stock", v["stock"], "plan", v["plan"][0], "with real promo", v["sc"].get(f"0_1_{round(v['real_discount'], -1)}", [0])[0], "actual", v["actual"], v["real_discount"], v["planned"], v["price"], v["p"], v["urgent"], v["moq"])
print(out["week"], out["K"])
