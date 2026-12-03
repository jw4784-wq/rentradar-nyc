"""Step 8: rent seasonality (cheapest month to sign) and a forecasting backtest on 2024.

Data: StreetEasy public median asking rent (all unit types) for NYC, boroughs and neighbourhoods.
Our run: NYC cheapest in January, priciest in August, 4.9% apart. Median MAPE on 2024 across
149 areas: naive 6.62%, same month last year 7.36%, last value + seasonality 6.34%.
"""
import io
import re
import zipfile

import pandas as pd
import requests

from common import DATA

# 1) Download StreetEasy's master report and read median asking rent
r = requests.get("https://cdn-charts.streeteasy.com/Master%20Report.zip", timeout=300)
r.raise_for_status()
outer = zipfile.ZipFile(io.BytesIO(r.content))
inner_name = [n for n in outer.namelist() if "medianAskingRent_All" in n][0]
inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
rent = pd.read_csv(inner.open(inner.namelist()[0]))

# 2) Wide -> long: one row per area per month
date_cols = [c for c in rent.columns if re.match(r"^\d{4}-\d{2}$", str(c))]
id_cols = [c for c in rent.columns if c not in date_cols]
long = (rent.melt(id_vars=id_cols, value_vars=date_cols, var_name="month", value_name="rent")
            .dropna(subset=["rent"]))
long["date"] = pd.to_datetime(long["month"])
long.to_csv(f"{DATA}/rent_long.csv", index=False)
print("Months covered:", long["month"].min(), "to", long["month"].max())


def seasonal_index(s, end=None):
    """Rent / centred 12-month average, averaged by calendar month. `end` limits the data used."""
    s = s.sort_index()
    if end:
        s = s[:end]
    trend = s.rolling(12, center=True, min_periods=12).mean()
    ratio = (s / trend).dropna()
    return ratio.groupby(ratio.index.month).mean() if len(ratio) >= 36 else None


# 3) Seasonality per area (all data) -> used by the app
rows = []
for (area, atype), g in long.groupby(["areaName", "areaType"]):
    si = seasonal_index(g.set_index("date")["rent"])
    if si is None or len(si) < 12:
        continue
    rows += [(area, atype, mo, v) for mo, v in si.items()]
seas = pd.DataFrame(rows, columns=["area", "area_type", "month", "index"])
seas.to_csv(f"{DATA}/rent_seasonality.csv", index=False)

summary = (seas.groupby(["area", "area_type"])["index"]
           .agg(cheapest_month="idxmin", priciest_month="idxmax", lo="min", hi="max").reset_index())
summary["cheapest_month"] = summary["cheapest_month"].map(lambda i: int(seas.loc[i, "month"]))
summary["priciest_month"] = summary["priciest_month"].map(lambda i: int(seas.loc[i, "month"]))
summary["peak_vs_low_pct"] = ((summary["hi"] / summary["lo"] - 1) * 100).round(1)
print(summary[summary["area_type"].isin(["borough", "city"])]
      [["area", "cheapest_month", "priciest_month", "peak_vs_low_pct"]].to_string(index=False))

# 4) Backtest: forecast each month of 2024 from data through Dec 2023 (index uses <= 2023 only)
bt = []
for (area, atype), g in long.groupby(["areaName", "areaType"]):
    s = g.set_index("date")["rent"].sort_index()
    actual = s["2024"]
    si = seasonal_index(s, end="2023-12")
    if si is None or len(si) < 12 or len(actual) < 12 or len(s["2023"]) < 12:
        continue
    last = s[:"2023-12"].iloc[-1]
    naive = pd.Series(last, index=actual.index)
    same_month = pd.Series(s["2023"].values, index=actual.index)
    adj = pd.Series([last / si[12] * si[d.month] for d in actual.index], index=actual.index)
    mape = lambda f: (abs(f - actual) / actual).mean() * 100  # noqa: E731
    bt.append((area, atype, mape(naive), mape(same_month), mape(adj)))

bt = pd.DataFrame(bt, columns=["area", "area_type", "naive", "same_month_last_year", "last_value_plus_seasonality"])
bt.to_csv(f"{DATA}/rent_backtest.csv", index=False)
print(f"Areas: {len(bt)} | median MAPE on 2024")
print(bt[["naive", "same_month_last_year", "last_value_plus_seasonality"]].median().round(2).to_string())
print(f"Seasonal adjustment beats naive in {(bt['last_value_plus_seasonality'] < bt['naive']).mean():.0%} of areas")
