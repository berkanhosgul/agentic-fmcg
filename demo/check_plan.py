"""The browser's planner against the Python optimiser, on every promotion in the demo data."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic_fmcg.inventory import plan_orders

js = """const fs=require('fs');const {planItem}=require('./plan.js');const D=eval(fs.readFileSync('data.js','utf8').replace('const D=','(').replace(/;\\s*$/,')'));
const o=[];for(const it of D.items)for(const k in it.sc)for(const st of [it.stock,it.stock*.3])for(const u of [0,1]){const r=planItem(it,it.sc[k],st,D.kappa,D.K,u);o.push([it.name,k,st,u,r.cost,r.order,r.urgent])}console.log(JSON.stringify(o))"""
got = json.loads(subprocess.run(["node", "-e", js], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout)
D = json.loads(Path(__file__).with_name("data.js").read_text()[8:-2])
items = {i["name"]: i for i in D["items"]}
gap = []
for name, k, st, u, cost, order, urgent in got[:: int(sys.argv[1]) if len(sys.argv) > 1 else 7]:
    it = items[name]
    m, lo, hi = (np.array(v, float) for v in it["sc"][k])
    sd = (hi - lo) / 2.56
    ss = D["kappa"] * np.hypot(sd, np.r_[sd[1:], sd[-1]]) / np.sqrt(2) + it["floor"] + it["early"] * np.r_[m[1:], m[-1]]
    a = lambda v: np.array([v], float)
    ss[0] = it["z"] * max(0, hi[0] - m[0]) / 1.28
    r = plan_orders(a(st), np.zeros((1, 4)), m[None], ss[None], a(it["h"]), a(it["p"]), a(it["p"] * .25), D["K"], a(it["moq"]), 1e9, a(it["urgent"]) if u else None)
    gap.append((cost - r["cost"]) / max(r["cost"], 1))
gap = np.array(gap)
print(len(gap), "cases; browser cost above the optimiser: median %.2f%%, 95th percentile %.2f%%, worst %.2f%%; lowest %.2f%%" % tuple(100 * v for v in (np.median(gap), np.quantile(gap, .95), gap.max(), gap.min())))
