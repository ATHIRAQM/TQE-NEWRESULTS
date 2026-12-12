
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# SETTINGS
# ============================================================

FOLDER = Path(
    "qnt_highest_degree_min_resources_results_edge_aware_labels"
)


MONITOR_COUNTS = [2, 3, 4, 5, 6]

OUTPUT_PDF = FOLDER / "resource_vs_average_link_crb.pdf"
OUTPUT_PNG = FOLDER / "resource_vs_average_link_crb.png"
OUTPUT_CSV = FOLDER / "combined_monitor_results.csv"

FONT_SIZE = 22
LINE_WIDTH = 2.5
MARKER_SIZE = 10

# ============================================================
# READ AND COMBINE CSV FILES
# ============================================================

frames = []

for m in MONITOR_COUNTS:

    filename = FOLDER / f"comparison_m{m}.csv"

    if not filename.exists():
        raise FileNotFoundError(
            f"Missing file: {filename}\n"
            f"Save the result for m={m} as comparison_m{m}.csv"
        )

    data = pd.read_csv(filename)

    if len(data) != 1:
        raise ValueError(
            f"Expected one result in {filename}, "
            f"but found {len(data)} rows."
        )

    if int(data.iloc[0]["monitors"]) != m:
        raise ValueError(
            f"Monitor count mismatch in {filename}"
        )

    frames.append(data)

df = pd.concat(frames, ignore_index=True)
df = df.sort_values("monitors").reset_index(drop=True)

required_columns = [
    "monitors",
    "resource_cost",
    "avg_link_crb"
]

df[required_columns].to_csv(OUTPUT_CSV, index=False)

print("\nHIGHEST-DEGREE MONITOR PLACEMENT RESULTS\n")
print(df[required_columns].to_string(index=False))

# ============================================================
# PLOT RESOURCE COST VS AVERAGE LINK CRB
# ============================================================

fig, ax = plt.subplots(figsize=(9, 6.5))

# Sort by resource cost
plot_df = df.sort_values("resource_cost")

x = plot_df["resource_cost"].to_numpy(dtype=float)
y = plot_df["avg_link_crb"].to_numpy(dtype=float)
m_values = plot_df["monitors"].to_numpy(dtype=int)

if not np.all(np.isfinite(y)) or np.any(y <= 0):
    raise ValueError(
        "Average link CRB values must be finite and positive."
    )

# Main curve
ax.plot(
    x,
    y,
    color="tab:blue",
    marker="o",
    markersize=MARKER_SIZE,
    linewidth=LINE_WIDTH,
    zorder=3
)

# ============================================================
# HIGHLIGHT FIVE-MONITOR RESULT
# ============================================================

five = df[df["monitors"] == 5].iloc[0]

ax.scatter(
    five["resource_cost"],
    five["avg_link_crb"],
    color="tab:red",
    s=130,
    zorder=5
)

# ============================================================
# MONITOR LABEL POSITIONS
# ============================================================

# Values are offsets in points: (horizontal, vertical)
# Adjust these if you want to move individual labels.

label_offsets = {
    2: (-5, 18),
    3: (10, -10),
    4: (10, -2),
    5: (-40, 18),
    6: (12, 5)
}

for cost, crb, m in zip(x, y, m_values):

    dx, dy = label_offsets[int(m)]

    ax.annotate(
        rf"$m={m}$",
        xy=(cost, crb),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=FONT_SIZE,
        ha="left",
        va="center",
        zorder=6,
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.95,
            pad=0.5
        )
    )

# ============================================================
# AXIS FORMATTING
# ============================================================

ax.set_xlabel(
    "Total resource cost",
    fontsize=FONT_SIZE
)

ax.set_ylabel(
    "Average link CRB",
    fontsize=FONT_SIZE
)

# Logarithmic CRB axis
ax.set_yscale("log")

ax.tick_params(
    axis="both",
    which="major",
    labelsize=FONT_SIZE
)

ax.tick_params(
    axis="both",
    which="minor",
    labelsize=FONT_SIZE
)

ax.grid(
    True,
    which="major",
    linestyle="--",
    linewidth=0.8,
    alpha=0.3
)

ax.margins(x=0.16, y=0.20)

fig.tight_layout()

# ============================================================
# SAVE FIGURE
# ============================================================

fig.savefig(
    OUTPUT_PDF,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_PNG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSaved files:")
print(OUTPUT_PDF)
print(OUTPUT_PNG)
print(OUTPUT_CSV)