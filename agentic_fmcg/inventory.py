"""Inventory tool: when to order and how much.

A small mixed-integer model over the next weeks, solved again every week with HiGHS.

    min  sum_it  h_i I_it  +  p_i B_it  +  s_i V_it  +  K y_it  +  (e_i Q_expedite)
    s.t. stock balance with lead time, minimum order quantity, shared warehouse capacity,
         I_it + V_it >= SS_it   (V: how far stock is below the safety stock)

B is unmet demand (lost, not delivered later). Safety stock comes from the forecast range, not from a fixed number of weeks.
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def plan_orders(stock, arriving, demand, safety, h, p, s, K, moq, capacity, expedite_cost=None, lead=1):
    """stock[i]; arriving[i,t] = open orders landing in week t; demand[i,t]; safety[i,t].
    An order placed now lands `lead` weeks from now. Returns orders[i,t], expedite[i] (lands this week), plan stock and cost."""
    n, T = demand.shape
    nv = 6 * n * T  # I, B, V, Q, y, E
    ix = lambda k, i, t: k * n * T + i * T + t
    c = np.zeros(nv)
    lo, hi, integ = np.zeros(nv), np.full(nv, np.inf), np.zeros(nv)
    big = demand.sum(axis=1) + safety.max(axis=1) + moq + 1
    A = lil_matrix((3 * n * T + T, nv))
    bl, bu = np.full(A.shape[0], -np.inf), np.full(A.shape[0], np.inf)
    r = 0
    for i in range(n):
        for t in range(T):
            c[ix(0, i, t)], c[ix(1, i, t)], c[ix(2, i, t)], c[ix(4, i, t)] = h[i], p[i], s[i], K
            hi[ix(1, i, t)] = max(demand[i, t], 0)
            hi[ix(4, i, t)], integ[ix(4, i, t)] = 1, 1
            if expedite_cost is None or t > 0:
                hi[ix(5, i, t)] = 0
            else:
                c[ix(5, i, t)] = expedite_cost[i]
            # balance: I_t = I_t-1 + open orders + Q_t-lead + E_t - (D_t - B_t)
            A[r, ix(0, i, t)], A[r, ix(1, i, t)], A[r, ix(5, i, t)] = 1, -1, -1
            if t > 0:
                A[r, ix(0, i, t - 1)] = -1
            if t - lead >= 0:
                A[r, ix(3, i, t - lead)] = -1
            bl[r] = bu[r] = (stock[i] if t == 0 else 0) + arriving[i, t] - demand[i, t]
            r += 1
            A[r, ix(0, i, t)], A[r, ix(2, i, t)], bl[r] = 1, 1, safety[i, t]
            r += 1
            A[r, ix(3, i, t)], A[r, ix(4, i, t)], bu[r] = 1, -big[i], 0
            r += 1
            lo[ix(3, i, t)] = 0
    for t in range(T):
        for i in range(n):
            A[r, ix(0, i, t)] = 1
        # capacity may already be exceeded by stock on hand: never make the model infeasible
        bu[r] = max(capacity, stock.sum() + arriving[:, :t + 1].sum())
        r += 1
    M = lil_matrix((n * T, nv))
    for i in range(n):
        for t in range(T):
            M[i * T + t, ix(3, i, t)], M[i * T + t, ix(4, i, t)] = 1, -moq[i]
    res = milp(c, constraints=[LinearConstraint(A.tocsr(), bl, bu), LinearConstraint(M.tocsr(), 0, np.inf)],
               integrality=integ, bounds=Bounds(lo, hi), options={"mip_rel_gap": 0.02, "time_limit": 1})
    if res.x is None:
        raise RuntimeError(f"No plan found: {res.message}")
    g = lambda k: res.x[k * n * T:(k + 1) * n * T].reshape(n, T)
    return {"orders": np.round(g(3)), "expedite": np.round(g(5)[:, 0]), "stock": g(0), "unmet": g(1), "cost": float(res.fun)}
