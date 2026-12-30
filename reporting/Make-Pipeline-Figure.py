"""Draw the study pipeline (Figure 1 of the paper) as a PNG with matplotlib.

Output: output/figures/fig0_pipeline.png
"""
import os
from pathlib import Path

# Paths below are relative to the project folder, so always run from there.
os.chdir(Path(__file__).resolve().parent.parent)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG = Path("output/figures")
FIG.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 46)
ax.axis("off")

BLUE, GREY, GREEN = "#dbe8f5", "#ececec", "#dff0d8"


def box(x, y, w, h, text, color=BLUE, size=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0",
                                fc=color, ec="#444444", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.3)


def arrow(x1, y1, x2, y2, style="-|>", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color="#333333", lw=0.9, ls=ls,
                                shrinkA=0, shrinkB=0))


# Row 1, left to right: data
W, Y1 = 17.6, 33
xs = [0.5, 20.9, 41.3, 61.7, 82.1]
labels = ["OpenAlex API\nTopics and Works",
          "Topic universe\nPhysical Sciences\n>= 5,000 works",
          "Exact yearly counts\npapers, open\naccess, collaboration",
          "Topic-year table\n2000-2025\n1,526 topics",
          "Temporal panel\none row per topic\nper cutoff"]
colors = [BLUE, BLUE, BLUE, BLUE, GREEN]
for x, t, c in zip(xs, labels, colors):
    box(x, Y1, W, 10.5, t, c)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(a + W + 0.4, Y1 + 5.25, b - 0.4, Y1 + 5.25)

# Row 2, right to left: features and label -> evaluation -> compared methods
Y2 = 17.5
box(70, Y2, 29.5, 10.5, "Features: years up to the cutoff\nLabel: the two years after", GREEN)
box(36, Y2, 29.5, 10.5, "Purged rolling-origin\nevaluation (train on earlier\ncutoffs only)", GREEN)
box(0.5, Y2, 31, 10.5, "Compared methods\nbaselines: growth rules,\npersistence, random\nmodels: logistic regression, XGBoost", GREY, 6.4)
arrow(90.9, Y1 - 0.4, 84.75, Y2 + 10.9)
arrow(69.6, Y2 + 5.25, 66.0, Y2 + 5.25)
arrow(35.6, Y2 + 5.25, 32.0, Y2 + 5.25)

# Row 3: results and forecast benchmark
Y3 = 2
box(0.5, Y3, 31, 10.5, "PR-AUC, precision@K, lift,\nbootstrap intervals", GREEN)
arrow(16, Y2 - 0.4, 16, Y3 + 10.9)
box(54, Y3, 45.5, 10.5, "Forecast benchmark of paper counts\nnaive, mean3, drift5, logtrend5, damped", BLUE)
arrow(67.5, Y1 - 0.4, 67.5, Y3 + 10.9)
arrow(53.6, Y3 + 5.25, 32.0, Y3 + 5.25)

fig.savefig(FIG / "fig0_pipeline.png", dpi=150, bbox_inches="tight")
print("wrote", FIG / "fig0_pipeline.png")
