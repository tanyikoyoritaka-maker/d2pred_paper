from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
data = pd.read_csv(root / "device_rmse_audit/acall_one_factor.csv").rename(
    columns={"task": "dataset", "RMSE": "device_mean_RMSE_cycles"})
tasks = ("ACAll", "ACSim", "ACCom")
factors = {
    "gamma": r"Sensitivity $\gamma$",
    "minimum_segment_length": r"Minimum segment length $m$",
    "maximum_change_points": r"Split limit $K_{\rm cp}$",
    "maximum_tokens": r"Token budget $K$",
    "prefix_start": "Start (cycles)",
    "prefix_stride": "Stride (cycles)",
    "maximum_prefixes": "Maximum prefixes per device",
}
references = data.loc[data.default].groupby("dataset").device_mean_RMSE_cycles.first()
data["full_reference_RMSE_cycles"] = data.dataset.map(references)
data["relative_RMSE_to_full"] = data.device_mean_RMSE_cycles / data.full_reference_RMSE_cycles
assert len(data) == 78 and not data.duplicated(["dataset", "factor", "value"]).any()
assert set(data.dataset) == set(tasks) and set(data.factor) == set(factors)
np.testing.assert_allclose(data.relative_RMSE_to_full, data.device_mean_RMSE_cycles / data.full_reference_RMSE_cycles, rtol=0, atol=1e-12)
table = (root / "sections/registered_sensitivity_results.tex").read_text()
row_values = []
for line in table.splitlines():
    if line.startswith(tasks):
        row_values.append(float(re.search(r"\d+\.\d{2}", line.split("&")[3]).group()))
assert sorted(row_values) == sorted(data.device_mean_RMSE_cycles.round(2))
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 4, figsize=(10, 4.5), layout="constrained")
data["delta_percent"] = (data.relative_RMSE_to_full - 1) * 100
styles = (("#235c91", "o", "-"), ("#b04b27", "s", "--"), ("#20745d", "^", "-."))
handles = []
for ax, (factor, label) in zip(axes.ravel(), factors.items()):
    ax.axhline(0, color="0.67", lw=0.8)
    for task, (colour, mark, line) in zip(tasks, styles):
        rows = data[(data.dataset == task) & (data.factor == factor)].sort_values("value")
        artist, = ax.plot(rows.value, rows.delta_percent, color=colour, marker=mark,
                          linestyle=line, linewidth=1.35, markersize=3.8, label=task)
        if ax is axes[0, 0]:
            handles.append(artist)
    ax.set_xticks(rows.value, [f"{value:g}" for value in rows.value])
    ax.set_title(label)
    ax.grid(axis="y", color="0.9")
    ax.spines[["top", "right"]].set_visible(False)
for ax in axes[:, 0]:
    ax.set_ylabel("RMSE change (%)")
axes[-1, -1].axis("off")
axes[-1, -1].legend(handles=handles, loc="center", frameon=False)
fig.savefig(root / "fig/sensitivity_relative_rmse.pdf", metadata={"CreationDate": None, "ModDate": None})
columns = ["dataset", "factor", "value", "device_mean_RMSE_cycles", "full_reference_RMSE_cycles", "relative_RMSE_to_full"]
data[columns].to_csv(root / "figure_source/sensitivity_relative_rmse_data.csv", index=False)
