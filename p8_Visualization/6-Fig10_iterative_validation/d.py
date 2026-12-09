"""Generate panel D: radar comparison of r2 and R2.

Outputs
-------
Figure_D_radar_viridis_600dpi.png
Figure_D_radar_viridis_600dpi.tiff
"""

from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np


# -----------------------------------------------------------------------------
# Global appearance
# -----------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# -----------------------------------------------------------------------------
# Normalized data used in panel D
# -----------------------------------------------------------------------------
categories = ["T", "speed", "time", "ratio", "V total", "Vmicro", "SSA", "AdsSTP"]

series = {
    "r2": [0.8685, 0.8630, 0.4843, 0.5400, 0.6636, 0.8738, 1.0000, 1.0000],
    "R2": [0.8689, 0.8600, 0.4889, 0.6000, 0.4633, 0.8835, 0.9574, 0.9774],
}


# Original panel-D viridis colors: bright yellow for r2 and deep purple for R2.
colors = {
    "r2": plt.colormaps["viridis"](1.00),
    "R2": plt.colormaps["viridis"](0.00),
}


# -----------------------------------------------------------------------------
# Radar chart
# -----------------------------------------------------------------------------
n_axes = len(categories)
angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False)
closed_angles = np.r_[angles, angles[0]]

fig, ax = plt.subplots(figsize=(4.4, 4.1), dpi=150, subplot_kw={"polar": True})

# Start at the top and proceed clockwise, matching the reference panel.
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

ax.set_ylim(0.0, 1.2)
ax.set_yticks([0.0, 0.4, 0.8, 1.2])
ax.set_yticklabels([])
ax.set_rlabel_position(0)
ax.tick_params(axis="y", pad=1)

# Build an octagonal radar grid instead of Matplotlib's circular polar grid.
ax.set_xticks([])
ax.grid(False)
ax.spines["polar"].set_visible(False)

grid_color = "#AFAFAF"
for angle in angles:
    ax.plot(
        [angle, angle],
        [0.0, 1.2],
        color=grid_color,
        linewidth=0.55,
        alpha=0.80,
        zorder=0,
    )

for radius in [0.4, 0.8, 1.2]:
    ax.plot(
        closed_angles,
        np.full(n_axes + 1, radius),
        color="#777777" if radius == 1.2 else grid_color,
        linewidth=0.80 if radius == 1.2 else 0.55,
        alpha=0.90 if radius == 1.2 else 0.80,
        zorder=0,
    )

# Draw radial tick labels manually so that the outer 1.2 label can sit lower.
for radius, tick_text in zip([0.0, 0.4, 0.8, 1.2], ["0.0", "0.4", "0.8", "1.2"]):
    vertical_shift = 0.0 if radius == 1.2 else 1.8
    ax.annotate(
        tick_text,
        xy=(0.0, radius),
        xytext=(1.5, vertical_shift),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=6,
        path_effects=[path_effects.withStroke(linewidth=0.3, foreground="black")],
        zorder=-1,
        annotation_clip=False,
    )

# Place every axis label the same 5-point distance from its corresponding tip.
label_offset = 5.0
for angle, category in zip(angles, categories):
    dx = label_offset * np.sin(angle)
    dy = label_offset * np.cos(angle)
    horizontal_alignment = "center" if abs(dx) < 1e-8 else ("left" if dx > 0 else "right")
    vertical_alignment = "center" if abs(dy) < 1e-8 else ("bottom" if dy > 0 else "top")
    ax.annotate(
        category,
        xy=(angle, 1.2),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=horizontal_alignment,
        va=vertical_alignment,
        fontsize=10,
        annotation_clip=False,
    )

for label, values in series.items():
    closed_values = np.r_[values, values[0]]
    ax.plot(
        closed_angles,
        closed_values,
        label=label,
        color=colors[label],
        linewidth=1.35,
        marker="s",
        markersize=3.2,
        markerfacecolor=colors[label],
        markeredgecolor=colors[label],
        markeredgewidth=0.5,
        alpha=0.95,
        zorder=3,
    )

# Keep the legend centered below the radar chart. No panel letter is added.
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=2,
    frameon=False,
    fontsize=12,
    handlelength=2.3,
    handletextpad=0.45,
    columnspacing=1.8,
    borderaxespad=0.0,
)

fig.subplots_adjust(left=0.10, right=0.90, top=0.92, bottom=0.22)


# -----------------------------------------------------------------------------
# Export at 600 dpi
# -----------------------------------------------------------------------------
output_dir = Path.cwd()
png_path = output_dir / "Figure_D_radar_viridis_600dpi.png"
tiff_path = output_dir / "Figure_D_radar_viridis_600dpi.tiff"

fig.savefig(
    png_path,
    dpi=600,
    bbox_inches="tight",
    pad_inches=0.05,
    facecolor="white",
)
fig.savefig(
    tiff_path,
    dpi=600,
    bbox_inches="tight",
    pad_inches=0.05,
    facecolor="white",
    pil_kwargs={"compression": "tiff_lzw"},
)

print(f"Saved: {png_path}")
print(f"Saved: {tiff_path}")

plt.show()
