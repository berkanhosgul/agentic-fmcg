"""Turns two public sales datasets into one weekly table: item, week, units, price, promo.

Raw files are not in this repository. Download them yourself:
  detergent: Kilts Center, Chicago Booth, Dominick's (wlnd.csv, upclnd.csv), academic use only
  ecuador:   Kaggle, Store Sales - Time Series Forecasting (zip)

python pilots/prepare_data.py detergent wlnd.csv upclnd.csv
python pilots/prepare_data.py detergent_holdout wlnd.csv upclnd.csv
python pilots/prepare_data.py ecuador store-sales-time-series-forecasting.zip
"""
import sys
import zipfile

import numpy as np
import pandas as pd


def detergent(movement, products, n_items=20, test_weeks=104, skip=0):
    d = pd.read_csv(movement, usecols=lambda c: c.upper() in {"STORE", "UPC", "WEEK", "MOVE", "QTY", "PRICE", "SALE", "PROFIT", "OK"})
    d.columns = d.columns.str.upper()
    u = pd.read_csv(products, encoding="latin1")
    u.columns = u.columns.str.upper()
    d = d[(d["OK"] == 1) & (d["PRICE"] > 0)].merge(u[["UPC", "DESCRIP", "SIZE", "NITEM"]], on="UPC")
    d["unit_price"] = d["PRICE"] / d["QTY"].clip(lower=1)
    d["deal"] = d["SALE"].notna().astype(float)
    g = d.groupby(["NITEM", "WEEK"]).agg(units=("MOVE", "sum"), price=("unit_price", "mean"), promo=("deal", "mean"),
                                         margin=("PROFIT", "mean"), stores=("STORE", "nunique")).reset_index()
    last = g["WEEK"].max()
    # choose items before the test period only: sold every week of the previous year and still sold afterwards
    pre = g[(g["WEEK"] > last - test_weeks - 60) & (g["WEEK"] <= last - test_weeks)]
    ok = pre.groupby("NITEM").agg(n=("WEEK", "nunique"), units=("units", "sum"))
    alive = g[g["WEEK"] > last - test_weeks].groupby("NITEM")["WEEK"].nunique()
    ok = ok[(ok["n"] >= 0.9 * pre["WEEK"].nunique()) & (alive.reindex(ok.index).fillna(0) >= 0.95 * g[g["WEEK"] > last - test_weeks]["WEEK"].nunique())]
    keep = ok.sort_values("units", ascending=False).iloc[skip:skip + n_items].index
    g = g[g["NITEM"].isin(keep)]
    name = d[d["NITEM"].isin(keep)].groupby("NITEM").agg(name=("DESCRIP", lambda s: s.value_counts().index[0]), size=("SIZE", lambda s: s.value_counts().index[0]))
    g = g.merge(name, left_on="NITEM", right_index=True)
    g["item"] = g["name"].str.replace(r"[~$#]|PP.*|\$.*", "", regex=True).str.strip() + " " + g["size"] + " #" + g["NITEM"].astype(str).str[-4:]
    g["date"] = pd.Timestamp("1989-09-14") + pd.to_timedelta((g["WEEK"] - 1) * 7, unit="D")
    return g.rename(columns={"WEEK": "week"})[["item", "week", "date", "units", "price", "promo", "margin"]]


def detergent_holdout(movement, products):
    """The next 20 items: not looked at until the method was locked."""
    return detergent(movement, products, skip=20)


def ecuador(path, families=("CLEANING", "HOME CARE", "PERSONAL CARE", "BEAUTY"), n_cities=5):
    z = zipfile.ZipFile(path)
    t = pd.read_csv(z.open("train.csv"), parse_dates=["date"])
    s = pd.read_csv(z.open("stores.csv"))
    t = t[t["family"].isin(families)].merge(s[["store_nbr", "city"]], on="store_nbr")
    top = t.groupby("city")["sales"].sum().nlargest(n_cities).index
    t = t[t["city"].isin(top)]
    t["ws"] = t["date"].dt.to_period("W-SUN").dt.start_time
    n = t.groupby("ws")["date"].nunique()
    t = t[t["ws"].isin(n[n >= 6].index)]
    g = t.groupby(["family", "city", "ws"]).agg(units=("sales", "sum"), promo=("onpromotion", "sum"), rows=("sales", "size")).reset_index()
    g["promo"] = g["promo"] / g["rows"]
    g["item"] = g["family"].str.title() + ", " + g["city"]
    g["week"] = ((g["ws"] - g["ws"].min()).dt.days // 7) + 1
    g["price"], g["margin"] = 1.0, 25.0
    return g.rename(columns={"ws": "date"})[["item", "week", "date", "units", "price", "promo", "margin"]]


if __name__ == "__main__":
    kind = sys.argv[1]
    out = {"detergent": detergent, "detergent_holdout": detergent_holdout, "ecuador": ecuador}[kind](*sys.argv[2:])
    out.to_parquet(f"data_{kind}.parquet")
    print(out.groupby("item").agg(weeks=("week", "nunique"), first=("week", "min"), last=("week", "max"), units=("units", "mean"), sd=("units", "std"), promo=("promo", "mean"), price=("price", "mean"), margin=("margin", "mean")).round(2).to_string())
    w = sorted(out["week"].unique())
    print("missing weeks:", sorted(set(range(w[0], w[-1] + 1)) - set(w)))
