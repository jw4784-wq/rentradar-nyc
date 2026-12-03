import os
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "make_charts.py")).read().split("# 1) Model comparison")[0])
labels = ["v1\n3B model, first prompt", "v2\n7B model, stricter prompt", "v3\nclearer fact wording"]
vals = [50, 46, 28]; correct = [25, 18, 28]; wrong = [4, 1, 0]
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.17)
x = np.arange(3)
bars = ax.bar(x, vals, 0.55, color=[GRAY, GRAY, BLUE])
for i, (v, c, w) in enumerate(zip(vals, correct, wrong)):
    ax.text(i, v + 1.2, f"{v}%", ha="center", fontsize=15, fontweight="bold", color=INK)
    ax.text(i, v / 2, f"{c} fully correct\n{w} wrong", ha="center", va="center", fontsize=11.5, color=SURF)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.tick_params(length=0)
ax.set_ylim(0, 60); ax.set_ylabel("Reports with an unsupported claim (%)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
finish(fig, ax, "Clearer fact wording cut unsupported claims from 50% to 28%",
       "50 AI building reports per version, each checked against the facts it was given",
       "fig8_llm_eval.png", source="Unsupported = any number, comparison or claim not found in the report's facts.")
print("ok")
