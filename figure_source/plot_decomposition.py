"""Render the AC case-study figures from the frozen prediction-cache exports."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent / "fig"
STYLES = {
    "DI": {"color": "#17688C", "lw": 1.30},
    "DWC": {"color": "#AF5919", "lw": 1.35, "ls": (0, (4, 2))},
    "EDC": {"color": "#226F60", "lw": 1.30},
}


def render(data, cases, filename):
    main_case = len(cases) == 1
    fig, axes = plt.subplots(
        2, len(cases), squeeze=False, sharex="col", sharey="row",
        figsize=(5.75 if main_case else 7.1, 3.35),
        height_ratios=(1.45, 1),
    )
    fig.subplots_adjust(
        left=0.14 if main_case else 0.12, right=0.955, bottom=0.16,
        top=0.79, wspace=0.15, hspace=0.14,
    )
    for column, case in enumerate(cases):
        rows = data.loc[data["dataset"].eq(case)]
        x = rows["normalized_cycle"]
        trend_axis, residual_axis = axes[:, column]
        for field in ("DI", "DWC"):
            trend_axis.plot(x, rows[field], **STYLES[field])
        residual_axis.axhline(0, color="#566166", lw=0.65, ls=":", zorder=1)
        residual_axis.plot(x, rows["EDC"], **STYLES["EDC"])
        unit = int(rows["unit"].iloc[0])
        trend_axis.set_title(f"{case}  |  Unit {unit}", fontsize=11, pad=7)
        residual_axis.set_xticks([0, 0.25, 0.5, 0.75, 1] if main_case else [0, 0.5, 1])
        residual_axis.set_xlim(0, 1)
        for axis in (trend_axis, residual_axis):
            axis.grid(axis="y", color="#DEE5E8", lw=0.60)
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#78848A")
            axis.tick_params(length=3, color="#78848A")
            axis.set_axisbelow(True)

    axes[0, 0].set_ylabel("DI and DWC")
    axes[1, 0].set_ylabel("EDC")
    axes[0, 0].margins(y=0.09)
    axes[1, 0].margins(y=0.12)
    fig.supxlabel("Normalised operation cycle", x=0.55, y=0.025)
    fig.legend(
        [Line2D([], [], **STYLES[key]) for key in STYLES], list(STYLES),
        loc="upper center", bbox_to_anchor=(0.55, 0.99), ncols=3,
        frameon=False, columnspacing=1.5,
    )
    fig.savefig(FIGURES / filename, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    data = pd.read_csv(HERE / "decomposition_figure_source.csv")
    cases = ("ACSim", "ACCom")
    assert set(data["dataset"]) == set(cases)
    for case, frame in data.groupby("dataset"):
        np.testing.assert_allclose(frame["normalized_cycle"], np.linspace(0, 1, 128))
        np.testing.assert_allclose(frame["DI"], frame["DWC"] + frame["EDC"], rtol=1e-5, atol=1e-6)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 10.5,
        "pdf.fonttype": 42,
    })
    render(data, cases, "decomposition_frozen_comparison.pdf")


if __name__ == "__main__":
    main()
