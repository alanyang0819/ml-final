import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


results = pd.DataFrame(
    [
        {
            "model": "Naive Bayes",
            "setting": "alpha=0.1",
            "mean_group_auc": 0.795,
        },
        {
            "model": "Logistic Regression",
            "setting": "C=1",
            "mean_group_auc": 0.832,
        },
        {
            "model": "Shallow NN",
            "setting": "layers=64, alpha=0.0001",
            "mean_group_auc": 0.832,
        },
        {
            "model": "Deep NN",
            "setting": "layers=64-32, alpha=0.0001",
            "mean_group_auc": 0.829,
        },
    ]
).sort_values("mean_group_auc")

labels = [
    f"{row.model} ({row.setting})"
    for row in results.itertuples(index=False)
]

fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
bars = ax.barh(
    np.arange(len(results)),
    results["mean_group_auc"],
    color="steelblue",
)
ax.set(
    title="Best Cross-Validated Setting per Model",
    xlabel="Mean identity-group ROC AUC",
    xlim=(0, 1),
    yticks=np.arange(len(results)),
    yticklabels=labels,
)
ax.bar_label(bars, fmt="%.3f", padding=5)
ax.grid(axis="x", alpha=0.3)
ax.set_axisbelow(True)

plt.show()
