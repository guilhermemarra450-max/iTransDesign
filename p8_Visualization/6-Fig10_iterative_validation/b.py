"""Reproduce panel B from the normalized data supplied by the user.

Outputs
-------
Figure_B_viridis_600dpi.png
Figure_B_viridis_600dpi.tiff
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter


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
# Normalized values used in panel B
# -----------------------------------------------------------------------------
specimens = [
    "R0-1",
    "R0-2",
    "R0-3",
    "R0-4",
    "R0-5",
    "R0-6",
    "R0-7",
    "R0-8",
    "R0-9",
    "R0-10",
    "R0-11",
    "R1",
    "R2",
    "R3",
]

series = {
    "T": [
        0.5556, 1.0000, 0.5556, 1.0000, 0.5556, 0.5556, 1.0000,
        1.0000, 0.7778, 0.7778, 0.7778, 0.9444, 0.8689, 0.7711,
    ],
    "speed": [
        0.2000, 0.2000, 1.0000, 1.0000, 0.2000, 1.0000, 0.2000,
        1.0000, 0.6000, 0.6000, 0.6000, 1.0000, 0.8600, 0.9100,
    ],
    "time": [
        1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
        1.0000, 0.6667, 0.6667, 0.6667, 0.6667, 0.4889, 0.9667,
    ],
    "ratio": [
        0.0000, 0.0000, 0.0000, 0.0000, 1.0000, 1.0000, 1.0000,
        1.0000, 0.5000, 0.5000, 0.5000, 1.0000, 0.6000, 0.8000,
    ],
    "AdsSTP": [
        0.4788, 0.4354, 0.3286, 0.4325, 0.4467, 0.4570, 0.8184,
        0.7792, 0.7455, 0.6611, 0.5912, 0.7044, 0.9774, 0.9774,
    ],
}


# Reversed Viridis: yellow -> yellow-green -> teal -> blue -> purple.
colors = plt.colormaps["viridis"](np.linspace(1.0, 0.0, len(series)))

x = np.arange(len(specimens))
fig, ax = plt.subplots(figsize=(6.2, 6.2), dpi=150)

for (label, values), color in zip(series.items(), colors):
    ax.plot(
        x,
        values,
        label=label,
        color=color,
        linewidth=1.15,
        marker="o",
        markersize=4.8,
        markerfacecolor="none",
        markeredgecolor=color,
        markeredgewidth=0.9,
        alpha=0.68,
        zorder=3,
    )

# Separator between the initial R0 experiments and the optimized experiments.
separator_x = 10.5
ax.axvline(
    separator_x,
    color="#B9A7DA",
    linestyle=(0, (4, 5)),
    linewidth=0.9,
    alpha=0.52,
    zorder=1,
)

# Axes and ticks
ax.set_xlim(-0.5, len(specimens) - 0.5)
ax.set_ylim(-0.08, 1.05)
legend_center_x = (separator_x + ax.get_xlim()[1]) / 2
# Match the original panel: axis-box height / width is approximately 0.86.
ax.set_box_aspect(0.86)
ax.set_xticks(x)
ax.set_xticklabels(
    specimens,
    rotation=-45,
    ha="left",
    rotation_mode="anchor",
    fontsize=9,
)
ax.set_yticks([0.0, 0.5, 1.0])
ax.set_yticks([0.25, 0.75], minor=True)
ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
ax.tick_params(axis="x", which="major", direction="out", length=4.5, width=1.0, labelsize=12)
ax.tick_params(axis="y", which="major", direction="out", length=4.5, width=1.0, labelsize=15)
ax.tick_params(axis="y", which="minor", direction="out", length=2.8, width=0.8)
ax.grid(False)

for spine in ax.spines.values():
    spine.set_color("#333333")
    spine.set_linewidth(1)

# Legend
ax.legend(
    loc="lower center",
    bbox_to_anchor=(legend_center_x, 0.02),
    bbox_transform=ax.get_xaxis_transform(),
    frameon=False,
    fontsize=10,
    handlelength=2.2,
    handletextpad=0.45,
    labelspacing=0.30,
    borderaxespad=0.0,
)

fig.subplots_adjust(left=0.15, right=0.98, top=0.94, bottom=0.22)

# Save beside the notebook/script working directory.
output_dir = Path.cwd()
png_path = output_dir / "Figure_B_viridis_600dpi.png"
tiff_path = output_dir / "Figure_B_viridis_600dpi.tiff"

fig.savefig(
    png_path,
    dpi=600,
    bbox_inches="tight",
    pad_inches=0.04,
    facecolor="white",
)
fig.savefig(
    tiff_path,
    dpi=600,
    bbox_inches="tight",
    pad_inches=0.04,
    facecolor="white",
    pil_kwargs={"compression": "tiff_lzw"},
)

print(f"Saved: {png_path}")
print(f"Saved: {tiff_path}")

plt.show()
