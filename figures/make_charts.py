"""Result charts for RentRadar NYC (numbers from the team's Colab backtest run, Nov 25 2026)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a8a8a8"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "")


SLIDE = os.environ.get("SLIDE") == "1"


def finish(fig, ax, title, subtitle, name, source="Source: NYC 311 + HPD data, backtest on winter 2024–25"):
    if SLIDE:  # slide version: the slide carries the title, so drop it and give the plot the room
        fig.subplots_adjust(top=min(fig.subplotpars.top + 0.13, 0.90))
        fig.text(0.04, 0.025, source, fontsize=10.5, color=INK2, ha="left")
        os.makedirs(OUT + "slide", exist_ok=True)
        fig.savefig(OUT + "slide/" + name, dpi=200)
        plt.close(fig)
        return
    fig.text(0.04, 0.95, title, fontsize=19, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.04, 0.885, subtitle, fontsize=13, color=INK2, ha="left", va="top")
    fig.text(0.04, 0.025, source, fontsize=10.5, color=INK2, ha="left")
    fig.savefig(OUT + name, dpi=200)
    plt.close(fig)


# 1) Model comparison: AUC by model, two targets ----------------------------------------
models = ["Baseline\n(last year's count)", "Logistic\nRegression", "Random\nForest", "Gradient-Boosted\nTrees"]
auc_heat = [0.783, 0.882, 0.904, 0.910]
auc_c = [0.816, 0.893, 0.917, 0.922]
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.17)
x = np.arange(len(models)); w = 0.36
b1 = ax.bar(x - w / 2 - 0.01, auc_heat, w, color=BLUE, label="Heat / hot-water complaint")
b2 = ax.bar(x + w / 2 + 0.01, auc_c, w, color=ORANGE, label="Class C (hazardous) violation")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.005, f"{r.get_height():.3f}",
                ha="center", va="bottom", fontsize=12, color=INK)
ax.axhline(0.5, color=INK2, lw=1, ls="--")
ax.set_ylim(0.45, 1.0); ax.set_xticks(x); ax.set_xticklabels(models)
ax.set_ylabel("AUC (dashed line = random guess)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.08))
finish(fig, ax, "Gradient-boosted trees rank risk best for both targets",
       "AUC on 172,630 buildings, trained on 2020–2023 and tested on winter 2024–25", "fig1_model_auc.png")

# 2) New-problem buildings: precision of top 10% -------------------------------------------
groups = ["Heat complaint\n(no heat complaint last year)", "Class C violation\n(no Class C last year)"]
base_prec = [6.7, 4.6]; gbt_prec = [34.6, 24.5]; base_rate = [7.1, 4.7]
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.17)
x = np.arange(2); w = 0.34
r1 = ax.bar(x - w / 2 - 0.01, base_prec, w, color=GRAY, label="Baseline: last year's count")
r2 = ax.bar(x + w / 2 + 0.01, gbt_prec, w, color=BLUE, label="Our model (GBT)")
for bars, vals in ((r1, base_prec), (r2, gbt_prec)):
    for r, v in zip(bars, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=13, color=INK, fontweight="bold" if bars is r2 else "normal")
for i, br in enumerate(base_rate):
    ax.hlines(br, i - 0.42, i + 0.42, colors=INK, lw=1.2, linestyles=":")
    ax.text(i + 0.43, br + 1.2, f"base rate {br}%", va="center", ha="left", fontsize=10.5, color=INK2)
ax.text(1 + w / 2, gbt_prec[1] + 4.2, "5.2× base rate", ha="center", fontsize=11.5, color=BLUE)
ax.text(0 + w / 2, gbt_prec[0] + 4.2, "4.9× base rate", ha="center", fontsize=11.5, color=BLUE)
ax.set_ylim(0, 44); ax.set_xlim(-0.6, 1.85); ax.set_xticks(x); ax.set_xticklabels(groups)
ax.set_ylabel("Hit rate in top 10% riskiest (%)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.08))
finish(fig, ax, "The model finds new problem buildings a simple rule cannot",
       "39% of 2024 heat-complaint buildings had none the year before; precision among the top 10% flagged",
       "fig2_new_problems.png")

# 3) AUC by building size ------------------------------------------------------------------
sizes = ["3–5 units\n(104,043 bldgs)", "6–19 units\n(41,045)", "20–49 units\n(15,678)", "50+ units\n(11,864)"]
s_heat = [0.797, 0.839, 0.867, 0.905]; s_c = [0.845, 0.854, 0.876, 0.911]
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.17)
x = np.arange(4); w = 0.36
b1 = ax.bar(x - w / 2 - 0.01, s_heat, w, color=BLUE, label="Heat / hot-water complaint")
b2 = ax.bar(x + w / 2 + 0.01, s_c, w, color=ORANGE, label="Class C (hazardous) violation")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.005, f"{r.get_height():.2f}",
                ha="center", va="bottom", fontsize=12, color=INK)
ax.axhline(0.5, color=INK2, lw=1, ls="--")
ax.set_ylim(0.45, 1.0); ax.set_xticks(x); ax.set_xticklabels(sizes)
ax.set_ylabel("AUC, GBT (dashed = random guess)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.08))
finish(fig, ax, "The model works for small and large buildings alike",
       "AUC by building size, winter 2024–25 (number of buildings in each group)", "fig3_auc_by_size.png")

# 4) Feature importance (heat) ----------------------------------------------------------------
feats = [("Heat complaints per unit, last year", 0.201), ("Days to close complaints, last year*", 0.159),
         ("Number of units", 0.149), ("Class B violations, last year", 0.141),
         ("Heat complaints, 3 years ago", 0.059), ("Heat complaints, 2 years ago", 0.046),
         ("Heat complaints, last year", 0.034), ("Borough", 0.028), ("Building age", 0.027),
         ("Class C violations, last year", 0.022)][::-1]
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(left=0.36, right=0.95, top=0.80, bottom=0.17)
y = np.arange(len(feats))
ax.barh(y, [v for _, v in feats], height=0.62, color=BLUE)
for i, (_, v) in enumerate(feats):
    ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=11.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels([n for n, _ in feats]); ax.tick_params(length=0)
ax.set_xlim(0, 0.24); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_xlabel("Feature importance (GBT)")
finish(fig, ax, "Size-adjusted complaint history drives heat-risk predictions",
       "Top 10 features for predicting a heat / hot-water complaint", "fig4_feature_importance.png",
       source="*Buildings with no complaints are coded −1, so this feature partly signals 'any complaint last year'.")

# 5) Heat complaints per housing year ----------------------------------------------------------
yrs = ["2019–20", "2020–21", "2021–22", "2022–23", "2023–24", "2024–25"]
vals = [172570, 190124, 232967, 237279, 246661, 279256]
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(left=0.10, right=0.97, top=0.78, bottom=0.14)
x = np.arange(len(yrs))
bars = ax.bar(x, [v / 1000 for v in vals], 0.6, color=BLUE)
for r, v in zip(bars, vals):
    ax.text(r.get_x() + r.get_width() / 2, v / 1000 + 3, f"{v / 1000:.0f}K", ha="center", fontsize=12, color=INK)
ax.set_xticks(x); ax.set_xticklabels(yrs); ax.set_ylim(0, 320); ax.tick_params(length=0)
ax.set_ylabel("Heat / hot-water complaints (thousands)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
finish(fig, ax, "Heat complaints rose 62% in five years",
       "311 heat / hot-water complaints routed to HPD, per housing year (Oct–Sep)", "fig5_heat_trend.png",
       source="Source: NYC 311 Service Requests. 2024–25 covers Oct 2024–May 2025 (data through May 2025).")
print("done")
