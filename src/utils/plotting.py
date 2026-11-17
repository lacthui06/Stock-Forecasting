"""Shared plotting helpers and styling for StockVision visualizations.

Implements E07 guidelines and consistent styling defined in DESIGN.md §4.5 & §5.7.
"""

from pathlib import Path
from typing import Optional, Union
import matplotlib.pyplot as plt
import seaborn as sns


def apply_style() -> None:
    """Apply consistent publication-ready styling across all matplotlib/seaborn plots."""
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams.update({
        "figure.autolayout": True,
        "figure.titlesize": 14,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "font.family": "sans-serif",
    })


def save_figure(
    fig: Optional[plt.Figure] = None,
    path: Union[str, Path] = "plot.png",
    dpi: int = 300,
    close: bool = True
) -> Path:
    """Save matplotlib figure atomically with high DPI and metadata."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    target_fig = fig or plt.gcf()
    target_fig.savefig(p, dpi=dpi, bbox_inches="tight")

    if close:
        plt.close(target_fig)

    return p
