"""Draw the raw-signal figure used on the final deck's motivation slide.

Reads one Online Boutique recording and plots the two metrics behind the
171.58 vs 14.99 comparison. Output: presentation/figures/caller_vs_root.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rca.baselines import metric_anomaly_scores
from rca.data import PROJECT_ROOT, load_case

CASE = "re1ob_productcatalogservice_loss_3"
PANELS = [("checkoutservice", "latency-90", "checkoutservice (caller)", "#B0532C"),
          ("productcatalogservice", "latency-50", "productcatalogservice (injected)", "#136860")]
OUT = PROJECT_ROOT / "presentation/figures/caller_vs_root.png"


def main():
    frame, injection, root, fault, _ = load_case(CASE)
    stats = metric_anomaly_scores(frame, injection)
    minutes = (frame.index - injection) / 60
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 13})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (service, metric, label, color) in zip(axes, PANELS):
        z = stats.loc[(service, metric), "z"]
        ax.plot(minutes, frame[(service, metric)], color=color, lw=1.6)
        ax.axvline(0, color="#1B3A38", ls="--", lw=1.2)
        ax.set_title(f"{label}\n{metric}, z = {z:.2f}", fontsize=14, color="#1B3A38", loc="left")
        ax.set_xlabel("Minutes from fault injection", color="#4A5C5A")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#4A5C5A")
    axes[0].set_ylabel("Recorded value", color="#4A5C5A")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(f"{CASE}: root={root}, fault={fault}; saved {OUT}")


if __name__ == "__main__":
    main()
