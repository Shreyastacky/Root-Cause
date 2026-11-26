"""Walk through a saved first-minute prediction for one Online Boutique incident."""

import argparse
import json

import pandas as pd

from rca.baselines import metric_anomaly_scores
from rca.data import PROJECT_ROOT, load_case
from rca.features import METRIC_TYPES, STATISTICS, extract_service_features
from rca.observation import observation_window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id", help="An Online Boutique benchmark case ID.")
    parser.add_argument("--metric", choices=METRIC_TYPES, default="cpu")
    args = parser.parse_args()
    try:
        frame, injection, root, fault, system = load_case(args.case_id)
    except KeyError as error:
        parser.error(str(error))

    before, after, status = observation_window(frame, injection, 60)
    print(f"{system} | {args.case_id} | annotated root {root} | fault {fault}")
    print(f"{len(before)} before-fault rows and {len(after)} rows in the first minute")
    if status != "ok":
        print(f"The recording has an unusable window ({status}). It counts as a miss in the all-cases result.")
        return

    source = PROJECT_ROOT / "results/observation/windows/per_case.csv"
    results = pd.read_csv(source, dtype={"observation": str})
    rows = results.loc[results.case_id.eq(args.case_id) & results.observation.eq("60")].set_index("method")
    print("Saved rankings from the held-out fold")
    for method, label in (("zscore_nonconst", "Z-score"), ("random_forest", "Random Forest")):
        row = rows.loc[method]
        top_three = json.loads(row.predicted_ranking)[:3]
        print(f"  {label}: {', '.join(top_three)} (root rank {row.rank_of_true_root:.0f})")

    clipped = pd.concat([before, after])
    if (root, args.metric) not in clipped.columns:
        print(f"The annotated root has no recorded {args.metric} column.")
        return
    stats = metric_anomaly_scores(clipped, injection).loc[(root, args.metric)]
    print(f"\n{root} {args.metric} measurements (recorded units)")
    print(f"  Before mean {stats.normal_mean:.8g}, sample std {stats.normal_std:.8g}")
    print(f"  First-minute mean {stats.anomalous_mean:.8g}")
    if stats.valid and stats.normal_std > 0:
        print(f"  Standardized mean shift {stats.z:.4f}")
    else:
        print("  The baseline skips this metric because it lacks data or before-fault variation.")
    print("The six features the forest receives for this metric")
    features = extract_service_features(clipped, injection).loc[root]
    for name in STATISTICS:
        print(f"  {name}: {features[f'{args.metric}__{name}']:.4f}")


if __name__ == "__main__":
    main()
