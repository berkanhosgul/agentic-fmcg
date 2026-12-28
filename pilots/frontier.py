"""How much stock does each way of planning need for the same service? Runs every setting on the test year and reads the
stock at 97% of demand served. This is a comparison of curves, so no setting is chosen on the test year."""
import json
import sys
from pathlib import Path

import numpy as np
import run_pilot as r

LEVELS = {"A": (2, 3, 4, 5, 6, 8, 10, 12, 15), "A2": (0.5, 1, 2, 4, 6, 8, 12, 16, 20), "B": [(1, f) for f in (0, 3, 6, 10, 15)], "C": [(1, f) for f in (0, 3, 6, 10)]}


def main(kind, target=0.97, seeds=2):
    pl = r.Pilot(f"data_{kind}.parquet")
    out = {}
    for s, grid in LEVELS.items():
        pts = sorted((np.mean([o["fill"] for o in v]), np.mean([o["stock_weeks"] for o in v]), np.mean([o["cost"] for o in v]))
                     for v in ([pl.run(s, g, pl.T - 52, pl.T, k) for k in range(seeds)] for g in grid))
        f, w, c = map(np.array, zip(*pts))
        ok = f.max() >= target >= f.min()
        out[s] = {"stock_weeks": float(np.interp(target, f, w)) if ok else None, "cost": float(np.interp(target, f, c)) if ok else None, "curve": [[round(float(x), 4) for x in p] for p in pts]}
    Path(f"results/frontier_{kind}.json").write_text(json.dumps({"target": target, "systems": out}, indent=1))
    print(kind, {k: (v["stock_weeks"] and round(v["stock_weeks"], 2), v["cost"] and round(v["cost"], 4), v["curve"]) for k, v in out.items()}, flush=True)


for k in sys.argv[1:]:
    main(k)
