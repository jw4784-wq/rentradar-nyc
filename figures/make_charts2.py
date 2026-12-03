import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd, numpy as np
import os
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "make_charts.py")).read().split("# 1) Model comparison")[0])   # reuse style + finish()

# 6) Temperature vs heat complaints ------------------------------------------------------
m = pd.read_csv(os.path.join(HERE, "..", "results", "weather_monthly.csv"), parse_dates=["date"])
hs = m[m["heat_season"]]
r = hs["tmean_f"].corr(hs["heat_complaints"])
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(left=0.10, right=0.97, top=0.76, bottom=0.14)
old, new = hs[hs["hyear"] < 2024], hs[hs["hyear"] == 2024]
ax.scatter(old["tmean_f"], old["heat_complaints"] / 1000, s=70, color=BLUE, edgecolor=SURF, lw=1.5,
           label="Heat-season months, 2019–2024")
ax.scatter(new["tmean_f"], new["heat_complaints"] / 1000, s=80, color=ORANGE, edgecolor=SURF, lw=1.5,
           label="Winter 2024–25")
for _, row in hs.sort_values("heat_complaints", ascending=False).head(3).iterrows():
    ax.annotate(row["date"].strftime("%b %Y"), (row["tmean_f"], row["heat_complaints"] / 1000),
                xytext=(8, 2), textcoords="offset points", fontsize=11, color=INK)
ax.set_xlabel("Monthly mean temperature, Central Park (°F)")
ax.set_ylabel("Heat complaints (thousands)")
ax.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.set_ylim(0, 75)
ax.legend(loc="upper right", frameon=False)
finish(fig, ax, "Colder months bring more heat complaints",
       f"Each dot is one heat-season month (Oct–May); correlation r = {r:.2f}", "fig6_weather.png",
       source="Sources: NYC 311 Service Requests; Open-Meteo historical weather archive.")

# 7) Rent seasonality, NYC -------------------------------------------------------------------
s = pd.read_csv(os.path.join(HERE, "..", "results", "rent_seasonality.csv"))
nyc = s[s["area"] == "NYC"].sort_values("month")
pct = (nyc["index"].values - 1) * 100
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
RED = "#ec4647"
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(left=0.10, right=0.97, top=0.76, bottom=0.12)
cols = [BLUE if v < 0 else RED for v in pct]
bars = ax.bar(range(12), pct, 0.66, color=cols)
for i, v in enumerate(pct):
    ax.text(i, v + (0.12 if v >= 0 else -0.12), f"{v:+.1f}%", ha="center",
            va="bottom" if v >= 0 else "top", fontsize=11, color=INK)
ax.axhline(0, color=INK2, lw=1)
ax.set_xticks(range(12)); ax.set_xticklabels(months); ax.tick_params(length=0)
ax.set_ylabel("Asking rent vs. 12-month average (%)"); ax.set_ylim(-3.2, 3.6)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="Cheaper than average"), Patch(color=RED, label="Pricier than average")],
          loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.08))
spread = (nyc["index"].max() / nyc["index"].min() - 1) * 100
finish(fig, ax, f"Signing in winter saves about {spread:.0f}% versus late summer",
       "NYC median asking rent by calendar month, relative to its 12-month average (2010–2026)",
       "fig7_rent_seasonality.png", source="Source: StreetEasy public data (median asking rent, all unit types).")
print("ok", round(spread, 1))
