"""The figure style, set once for every figure (spec analysis.md §1), following Jake's assignment 3.

Figures are drawn at the size they are printed in the report, so these font sizes are the sizes
on the page. Each figure is saved as PDF (for LaTeX) and PNG (for review), and with the same
metadata every time, so rebuilding an unchanged figure gives the same file.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; never open a window

import matplotlib.pyplot as plt  # noqa: E402  (must come after choosing the backend)
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

# The report's text width: the article class at 10 pt on US Letter.
FIGURE_WIDTH = 4.75
PANEL_HEIGHT = 2.4
PANEL_TITLE_SIZE = 8.5
TEXT_SIZE = 8
SMALL_TEXT_SIZE = 7

INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
# Shading for the starts near straight ahead and directly behind.
REGION_SHADE = "#f1f0ea"

# One colour per series, in this fixed order, so an E1 setting has the same colour in every
# figure. Line styles repeat the distinction for a greyscale print.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SERIES_LINESTYLES = ["-", "--", "-.", ":"]
# The reference lines: the oracle, and where the learning rate and ε stop falling.
REFERENCE_COLOR = MUTED_INK

# Without these, matplotlib writes the date and its version into each file.
PDF_METADATA = {"CreationDate": None, "Creator": None, "Producer": None}
PNG_METADATA = {"Software": None}


def new_figure(n_rows: int, n_columns: int, *, height_per_row: float) -> tuple[Figure, list[list[Axes]]]:
    """A figure at the report's width, with its panels as a list of rows."""
    figure, axes = plt.subplots(
        n_rows, n_columns, figsize=(FIGURE_WIDTH, height_per_row * n_rows), squeeze=False, layout="constrained",
    )
    return figure, [list(row) for row in axes]


def style_axes(ax: Axes, *, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=PANEL_TITLE_SIZE, color=INK)
    ax.set_xlabel(xlabel, fontsize=TEXT_SIZE, color=SECONDARY_INK)
    ax.set_ylabel(ylabel, fontsize=TEXT_SIZE, color=SECONDARY_INK)
    ax.grid(True, axis="y", color=GRIDLINE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED_INK, labelcolor=SECONDARY_INK, labelsize=SMALL_TEXT_SIZE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED_INK)


def legend_right_of(ax: Axes) -> None:
    """The panel's legend, outside it on the right, top-aligned."""
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=SMALL_TEXT_SIZE, frameon=False)
    for text in legend.get_texts():
        text.set_color(SECONDARY_INK)


def save_figure(figure: Figure, out_dir: Path, name: str) -> None:
    """Write name.pdf and name.png in out_dir, and close the figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_dir / f"{name}.pdf", metadata=PDF_METADATA)
    figure.savefig(out_dir / f"{name}.png", dpi=200, metadata=PNG_METADATA)
    plt.close(figure)
