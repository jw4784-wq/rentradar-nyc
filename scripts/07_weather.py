"""Step 7: how much does cold weather drive heat complaints?

Our run: r = -0.78 over heat-season months; +100 heating degree days in a month ~ +4,093 complaints,
holding the yearly trend fixed.
"""
import numpy as np
import pandas as pd
import requests
from pyspark.sql import functions as F

from common import DATA, get_spark

# 1) Daily mean temperature at Central Park, Jan 2019 - May 2025 (Open-Meteo archive)
params = dict(latitude=40.78, longitude=-73.97, start_date="2019-01-01", end_date="2025-05-31",
              daily="temperature_2m_mean", temperature_unit="fahrenheit", timezone="America/New_York")
w = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=120).json()
wd = pd.DataFrame({"date": pd.to_datetime(w["daily"]["time"]), "tmean_f": w["daily"]["temperature_2m_mean"]})
wd["hdd"] = (65 - wd["tmean_f"]).clip(lower=0)            # heating degree days, base 65 F
wm = wd.set_index("date").resample("MS").agg({"tmean_f": "mean", "hdd": "sum"}).reset_index()
wm["month"] = wm["date"].dt.strftime("%Y-%m")

# 2) Monthly heat complaints from the cleaned 311 data
spark = get_spark()
c311 = spark.read.parquet(f"{DATA}/parquet/311_all_clean")
heat_m = (c311.filter("category = 'heat'")
          .groupBy(F.date_format("created_ts", "yyyy-MM").alias("month")).count()
          .toPandas().rename(columns={"count": "heat_complaints"}))

m = wm.merge(heat_m, on="month").sort_values("month").reset_index(drop=True)
m["heat_season"] = m["date"].dt.month.isin([10, 11, 12, 1, 2, 3, 4, 5])
m["hyear"] = np.where(m["date"].dt.month >= 10, m["date"].dt.year, m["date"].dt.year - 1)

# 3) Correlation and a simple regression: complaints ~ HDD + yearly trend
hs = m[m["heat_season"]]
print("Correlation, all months:", round(m["tmean_f"].corr(m["heat_complaints"]), 3))
print("Correlation, heat-season months:", round(hs["tmean_f"].corr(hs["heat_complaints"]), 3))
X = np.column_stack([np.ones(len(hs)), hs["hdd"], hs["hyear"] - 2019])
coef, *_ = np.linalg.lstsq(X, hs["heat_complaints"], rcond=None)
print(f"+100 heating degree days in a month ~ +{coef[1] * 100:,.0f} heat complaints "
      f"(trend: +{coef[2]:,.0f} per month per year)")

totals = hs.groupby("hyear")[["hdd", "heat_complaints"]].sum()
print("\nHeat-season totals by housing year:\n", totals.round(0).to_string())
# Share of the 2023 -> 2024 rise explained by colder weather (our run: about 15%)
d_hdd = totals.loc[2024, "hdd"] - totals.loc[2023, "hdd"]
d_c = totals.loc[2024, "heat_complaints"] - totals.loc[2023, "heat_complaints"]
print(f"Weather explains {coef[1] * d_hdd / d_c:.0%} of the 2024-25 rise")

m.to_csv(f"{DATA}/weather_monthly.csv", index=False)
