"""Build the final report figures and scenario-level paired uncertainty estimate."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rca.data import list_cases, load_case
from rca.download import FINAL_DATA_DIR
from rca.final import FINAL_DIR
from rca.observation import OUTPUT_DIR


def main():
    scores = pd.read_csv(FINAL_DIR / "per_case.csv")
    ranks = scores.pivot(index=["scenario_group", "case_id"], columns="method", values="rank_of_true_root")
    forest, mad = ranks.random_forest.eq(1), ranks.mad_top3_mean.eq(1)
    # Resample whole scenarios so five repeated injections stay together.
    deltas = (forest.astype(float) - mad.astype(float)).groupby("scenario_group").mean()
    sampled = np.random.default_rng(42).choice(deltas.to_numpy(), size=(10000, len(deltas)))
    stats = {"both_first": int((forest & mad).sum()), "forest_only": int((forest & ~mad).sum()),
             "mad_only": int((~forest & mad).sum()), "neither_first": int((~forest & ~mad).sum()),
             "difference": float(forest.mean() - mad.mean()), "n_equal_size_scenarios": len(deltas),
             "scenario_bootstrap_95_percentile": np.quantile(sampled.mean(axis=1), [.025, .975]).tolist(),
             "resamples": 10000, "seed": 42}
    (FINAL_DIR / "paired.json").write_text(json.dumps(stats, indent=2) + "\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#84928e", "text.color": "#1b3133",
                         "axes.labelcolor": "#1b3133", "figure.dpi": 180})
    colors = ["#12685e", "#b45c2d", "#576c88"]
    methods = ["random_forest", "mad_top3_mean", "zscore_nonconst"]
    labels = ["Random Forest", "Top-three MAD", "Nonconstant z-score"]
    windows = pd.read_csv(OUTPUT_DIR / "windows/summary.csv")
    windows = windows.query("scope == 'overall' and evaluation_set == 'common_recordings'")
    fig, ax = plt.subplots(figsize=(7.2, 2.7), layout="constrained")
    for method, label, color in zip(methods, labels, colors):
        row = windows[windows.method.eq(method)].set_index("observation")
        ax.plot(range(4), 100*row.loc[["60","180","300","full"],"AC@1"], marker="o", label=label, color=color)
    ax.set(xticks=range(4), xticklabels=["60 seconds", "180 seconds", "300 seconds", "Full record"],
           ylabel="First-place hits (%)", ylim=(72, 100))
    ax.legend(ncol=3, loc="upper center", frameon=False, fontsize=9)
    fig.savefig(FINAL_DIR / "windows.png"); plt.close(fig)

    faults = ["cpu", "mem", "disk", "delay", "loss"]
    by_fault = scores.assign(hit=scores.rank_of_true_root.eq(1)).pivot_table(
        index="fault_type", columns="method", values="hit", aggfunc="sum")
    fig, ax = plt.subplots(figsize=(7.2, 2.8), layout="constrained")
    for j, (method, label, color) in enumerate(zip(methods, labels, colors)):
        bars = ax.bar(np.arange(5)+(j-1)*.25, by_fault.loc[faults, method], .23, color=color, label=label)
        ax.bar_label(bars, padding=1, fontsize=8)
    ax.set(xticks=range(5), xticklabels=["CPU", "Memory", "Disk", "Network delay", "Packet loss"],
           ylabel="First-place hits / 25", ylim=(0, 31))
    ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=9)
    fig.savefig(FINAL_DIR / "faults.png"); plt.close(fig)

    cases = list_cases(FINAL_DATA_DIR, subset="RE1-TT")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), layout="constrained")
    for ax, index, service in zip(axes, [0, 7], ["ts-auth-service", "ts-food-service"]):
        frame, start, *_ = load_case(cases[index])
        signal = frame.loc[(frame.index >= start-60) & (frame.index < start+60), (service, "cpu")]
        ax.plot(signal.index-start, signal, color=colors[0], lw=1.3)
        ax.axvline(0, color=colors[1], ls="--")
        ax.set(title=f"Incident {index+1:03d}  /  {service}", xlabel="Seconds from injection",
               ylabel="CPU (recorded units)")
    fig.savefig(FINAL_DIR / "case_signals.png"); plt.close(fig)


if __name__ == "__main__":
    main()
