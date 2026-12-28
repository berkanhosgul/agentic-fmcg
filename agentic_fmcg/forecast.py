"""Forecast tool: weekly demand per item with a likely range.

One LightGBM model learns from all items together. It predicts demand as a multiple of the item's
normal (non-promotion) level, so small and large items can learn from each other.
Known in advance: planned promotion depth and planned price. Everything else is taken from past weeks.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

H = 6  # weeks ahead


def to_panel(df):
    """item x week matrices; weeks missing for every item are dropped and the rest renumbered."""
    P = {c: df.pivot_table(index="item", columns="week", values=c, aggfunc="mean") for c in ("units", "price", "promo")}
    P["promo"] = P["promo"].fillna(0)
    P["price"] = P["price"].T.ffill().bfill().T
    P["date"] = df.groupby("week")["date"].first().reindex(P["units"].columns)
    P["margin"] = df.groupby("item")["margin"].mean()
    return P


def base_level(units, promo, t, window=13):
    """Normal weekly level before week t: median of recent weeks without a clear promotion."""
    a, p = units[:, max(0, t - 26):t], promo[:, max(0, t - 26):t]
    q = np.where(p < np.nanmax([0.15, np.nanmedian(p)]) + 1e-9, a, np.nan)[:, -26:]
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        v = q[i][~np.isnan(q[i])][-window:]
        if len(v) < 4:
            v = a[i][~np.isnan(a[i])][-window:]
        if len(v) >= 4:
            out[i] = max(np.median(v), 1.0)
    return out


def features(P, t, promo_plan=None, price_plan=None):
    """Rows for origin t (weeks < t are known) and horizons t .. t+H-1."""
    U, PR, X = (P[k].to_numpy(float) for k in ("units", "price", "promo"))
    n, T = U.shape
    base = base_level(U, X, t)
    ratio = U / base[:, None]
    doy = P["date"].dt.dayofyear.to_numpy()
    plan_x = X if promo_plan is None else promo_plan
    plan_p = PR if price_plan is None else price_plan
    ref_price = np.nanmedian(PR[:, max(0, t - 26):t], axis=1)
    rows = []
    for h in range(H):
        w = t + h
        if w >= T:
            break
        lag = lambda k: ratio[:, t - k] if t - k >= 0 else np.full(n, np.nan)
        f = {"h": np.full(n, h), "promo": plan_x[:, w], "price": plan_p[:, w] / ref_price,
             "promo_prev": plan_x[:, w - 1], "price_prev": plan_p[:, w - 1] / ref_price,
             "promo_prev2": plan_x[:, w - 2], "price_prev2": plan_p[:, w - 2] / ref_price,
             "rival_promo": (np.nansum(plan_x[:, w]) - plan_x[:, w]) / max(n - 1, 1),
             "sin": np.full(n, np.sin(2 * np.pi * doy[w] / 365)), "cos": np.full(n, np.cos(2 * np.pi * doy[w] / 365)),
             "lag1": lag(1), "lag2": lag(2), "lag3": lag(3), "lag4": lag(4),
             "mean4": np.nanmean(ratio[:, max(0, t - 4):t], axis=1), "mean13": np.nanmean(ratio[:, max(0, t - 13):t], axis=1),
             "last_year": ratio[:, w - 52] if w >= 52 else np.full(n, np.nan),
             "last_year_promo": X[:, w - 52] if w >= 52 else np.full(n, np.nan)}
        # what this item did in its own past promotions of similar depth
        past = X[:, :t]
        sim = np.abs(past - plan_x[:, [w]]) < 0.2
        r = np.where(sim & ~np.isnan(U[:, :t]), np.log1p(U[:, :t] / base[:, None]), np.nan)
        cnt = np.sum(~np.isnan(r), axis=1)
        f["own_similar"] = np.where(cnt >= 3, np.expm1(np.nanmean(np.where(cnt[:, None] > 0, r, 0), axis=1)), np.nan)
        d = pd.DataFrame(f)
        d["item"], d["t"], d["w"], d["base"], d["y"] = np.arange(n), t, w, base, U[:, w]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


COLS = ["h", "promo", "price", "promo_prev", "price_prev", "promo_prev2", "price_prev2", "rival_promo", "sin", "cos", "lag1", "lag2",
        "lag3", "lag4", "mean4", "mean13", "last_year", "last_year_promo", "own_similar"]
PRM = dict(learning_rate=0.04, num_leaves=24, min_child_samples=25, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0,
           n_estimators=350, verbose=-1, n_jobs=1, seed=7)


class ForecastTool:
    """fit() on weeks before t only; predict() gives mean, p10 and p90."""

    def __init__(self, panel):
        self.P = panel
        self._cache = {}

    def _train_rows(self, t):
        rows = []
        for s in range(30, t, 1):
            if s not in self._cache:
                self._cache[s] = features(self.P, s)
            r = self._cache[s]
            rows.append(r[r["w"] < t])
        d = pd.concat(rows, ignore_index=True)
        return d[d["y"].notna() & d["base"].notna()]

    def fit(self, t):
        d = self._train_rows(t)
        y = np.log1p(d["y"] / d["base"])
        w = np.sqrt(d["base"]) * np.exp(-(t - d["w"]) / 150)
        self.m = lgb.LGBMRegressor(objective="regression", **PRM).fit(d[COLS], y, sample_weight=w)
        # log error -> range, and a correction so that the mean is right in units; measured on held-out weeks
        cut = t - 26
        a, b = d[d["w"] < cut], d[(d["t"] >= cut)]
        ya = np.log1p(a["y"] / a["base"])
        m0 = lgb.LGBMRegressor(objective="regression", **PRM).fit(a[COLS], ya, sample_weight=np.sqrt(a["base"]))
        e = np.log1p(b["y"] / b["base"]) - m0.predict(b[COLS])
        hot = (b["promo"] > 0.3).to_numpy()
        self.q = {}
        for k in (False, True):
            v = e[hot == k] if (hot == k).sum() > 60 else e
            self.q[k] = (np.quantile(v, 0.1), np.quantile(v, 0.9))
        mu = np.expm1(m0.predict(b[COLS])) * b["base"]
        self.scale = float(np.clip(b["y"].sum() / mu.sum(), 0.85, 1.25))
        return self

    def predict(self, t, promo_plan=None, price_plan=None):
        f = features(self.P, t, promo_plan, price_plan)
        g = self.m.predict(f[COLS])
        hot = (f["promo"] > 0.3).to_numpy()
        lo = np.where(hot, self.q[True][0], self.q[False][0])
        hi = np.where(hot, self.q[True][1], self.q[False][1])
        out = f[["item", "w", "h", "y", "base", "promo"]].copy()
        out["mean"] = np.clip(np.expm1(g) * f["base"] * self.scale, 0, None)
        out["p10"] = np.clip(np.expm1(g + lo) * f["base"], 0, None)
        out["p90"] = np.clip(np.expm1(g + hi) * f["base"], 0, None)
        return out


def moving_average(P, t, window=8):
    U = P["units"].to_numpy(float)
    m = np.nanmean(U[:, t - window:t], axis=1)
    return np.repeat(m[:, None], H, axis=1)


def wape(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    k = ~np.isnan(y) & ~np.isnan(f)
    return float(np.abs(y[k] - f[k]).sum() / y[k].sum())


def promo_uplift_rule(P, t, promo_plan=None):
    """What a careful planner can do in a spreadsheet: normal level x this item's average uplift in similar past promotions."""
    U, X = P["units"].to_numpy(float), P["promo"].to_numpy(float)
    plan = X if promo_plan is None else promo_plan
    base = base_level(U, X, t)
    out = np.full((len(U), H), np.nan)
    band = lambda x: np.digitize(x, [0.15, 0.4, 0.7])
    past = band(X[:, :t])
    ratio = U[:, :t] / base[:, None]
    for h in range(min(H, U.shape[1] - t)):
        b = band(plan[:, t + h])
        for i in range(len(U)):
            v = ratio[i][(past[i] == b[i]) & ~np.isnan(ratio[i])]
            if b[i] == 0 or len(v) < 3:
                v = np.array([1.0]) if b[i] == 0 else ratio[(past == b[i]) & ~np.isnan(ratio)]
            out[i, h] = base[i] * np.mean(v[-20:])
    return out
