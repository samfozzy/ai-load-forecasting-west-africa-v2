import sys
sys.path.insert(0, "/home/claude/work/scripts")
from style import set_style
set_style()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG = "/home/claude/work/figures"

fig, ax = plt.subplots(figsize=(13, 9.8))
ax.set_xlim(0, 13); ax.set_ylim(0, 9.8)
ax.axis("off")

boxes = {}  # name -> (x, y, w, h)

def box(name, x, y, w, h, text, fc="#eaf2fb", ec="#2c5f8a", fs=9.5, fw="normal"):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                        linewidth=1.3, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(b)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, fontweight=fw,
            zorder=3, linespacing=1.45)
    boxes[name] = (x, y, w, h)
    return boxes[name]

def arrow(n1, n2, side1="bottom", side2="top"):
    x1, y1, w1, h1 = boxes[n1]
    x2, y2, w2, h2 = boxes[n2]
    p1 = {"right": (x1 + w1, y1 + h1/2), "bottom": (x1 + w1/2, y1), "top": (x1+w1/2, y1+h1),
          "left": (x1, y1+h1/2)}[side1]
    p2 = {"left": (x2, y2 + h2/2), "top": (x2 + w2/2, y2 + h2), "bottom": (x2+w2/2, y2),
          "right": (x2+w2, y2+h2/2)}[side2]
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13, color="#333333", lw=1.2, zorder=1)
    ax.add_patch(a)

# ---- Row A: Data (full width) ----
box("data", 0.5, 8.6, 12.0, 0.9,
    "17 OWID Renewable-Energy Datasets  (1965\u20132022, 214 countries)\nhydropower \u00B7 wind \u00B7 solar \u00B7 bioenergy \u00B7 geothermal",
    fc="#eef6ee", ec="#3a7d3a", fs=10.5)

# ---- Row B: Harmonisation (full width) ----
box("prep", 0.5, 7.2, 12.0, 0.9,
    "Harmonisation & Feature Engineering\nGlobal annual panel (n=57)  \u00B7  Country-year panel (n=7,198)  \u00B7  lag features \u00B7 scaling",
    fc="#fdf3e3", ec="#b5772e", fs=10.0)
arrow("data", "prep")

# ---- Row C: three model-family boxes (left/main) + country-panel box (right, separate column) ----
box("classical", 0.5, 5.8, 2.7, 0.9, "Classical Statistical\nARIMA \u00B7 Holt-Winters (ETS)", fs=9.2)
box("ml",        3.5, 5.8, 2.7, 0.9, "Machine Learning\nRandom Forest \u00B7 XGBoost \u00B7 SVR", fs=9.2)
box("dl",        6.5, 5.8, 2.7, 0.9, "Deep Learning\nLSTM \u00B7 GRU", fs=9.2)
box("panel",     9.7, 5.8, 2.8, 0.9, "Country-Panel\nDriver Analysis\n(RF \u00B7 XGBoost)",
    fc="#fdf3e3", ec="#b5772e", fs=9.0)

arrow("prep", "classical")
arrow("prep", "ml")
arrow("prep", "panel")
arrow("prep", "dl")

# ---- Row D: Hybrid AI module (left/main) + Feature Importance (right column) ----
box("hybrid", 1.5, 4.4, 6.7, 0.9,
    "Hybrid AI Module\nARIMA-LSTM Residual Correction  +  Stacking Ensemble (meta-learner)",
    fc="#fdeaea", ec="#a83232", fw="bold", fs=9.6)
box("featimp", 9.7, 4.4, 2.8, 0.9,
    "Feature Importance\nhydropower > wind >\nsolar > year",
    fc="#fdf3e3", ec="#b5772e", fs=9.0)

arrow("classical", "hybrid")
arrow("ml", "hybrid")
arrow("dl", "hybrid")
arrow("panel", "featimp")

# ---- Row E: Walk-forward evaluation (left/main only) ----
box("eval", 1.5, 3.0, 6.7, 0.9,
    "Walk-Forward Evaluation\nRMSE \u00B7 MAE \u00B7 MAPE \u00B7 R\u00B2   (2010\u20132021, 12 origins)",
    fc="#f3eefc", ec="#6a3ba0", fs=9.4)
arrow("hybrid", "eval")

# ---- Row F: Forecast output (left/main only) ----
box("forecast", 1.5, 1.6, 6.7, 0.9,
    "2022\u20132035 Forecast Extrapolation\n(energy-mix trajectory)",
    fc="#eef6ee", ec="#3a7d3a", fs=9.4)
arrow("eval", "forecast")

# ---- Row G: Policy insights (full width, merges both branches) ----
box("policy", 0.5, 0.2, 12.0, 0.9,
    "Policy-Relevant Insights\ntechnology growth trajectories  \u00B7  transition drivers  \u00B7  comparative model reliability",
    fc="#fff7d6", ec="#9c8a1f", fw="bold", fs=9.6)
arrow("forecast", "policy")
arrow("featimp", "policy")

fig.savefig(f"{FIG}/fig07_architecture_pipeline.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
print("Fig 7 rebuilt with verified non-overlapping coordinates.")

# ---- sanity check: verify no two boxes in the same row share overlapping x-ranges ----
import itertools
rows = {}
for name, (x, y, w, h) in boxes.items():
    rows.setdefault(round(y, 2), []).append((name, x, x + w))
overlap_found = False
for y, items in rows.items():
    items.sort(key=lambda t: t[1])
    for (n1, s1, e1), (n2, s2, e2) in zip(items, items[1:]):
        if e1 > s2:
            print(f"OVERLAP at y={y}: {n1} ({s1}-{e1}) overlaps {n2} ({s2}-{e2})")
            overlap_found = True
if not overlap_found:
    print("No horizontal overlaps detected among same-row boxes.")
