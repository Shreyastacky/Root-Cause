"""Evaluate fixed observation budgets and frozen cross-application transfer."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from rca.baselines import zscore_nonconst_rank
from rca.data import DEFAULT_DATA_DIR, PROJECT_ROOT, list_cases, load_case, service_names
from rca.download import DATASET_REPO, DATASET_REVISION, HOLDOUT_DATA_DIR, HOLDOUT_MANIFEST
from rca.features import FEATURE_COLUMNS, METRIC_TYPES, extract_service_features
from rca.metrics import rank_of_root, summarize
from rca.supervised import RF_PARAMETERS, make_model, make_splits, rank_candidate_scores


OUTPUT_DIR = PROJECT_ROOT / "results/observation"
DEVELOPMENT_MANIFEST = PROJECT_ROOT / "results/dataset_manifest.json"
HORIZONS = (60, 180, 300, None)
MAD_SCALE = 1.4826
MAD_TOP_K = 3


def mad_scores(before: pd.DataFrame, after: pd.DataFrame) -> pd.Series:
    """Median shift divided by scaled pre-injection MAD for each usable metric."""
    center = before.median()
    scale = MAD_SCALE * before.sub(center).abs().median()
    valid = (before.count() >= 2) & (after.count() >= 1) & (scale > 0)
    scores = after.median().sub(center).abs().div(scale.where(valid))
    return scores.where(np.isfinite(scores)).dropna()


def mad_rankings(before: pd.DataFrame, after: pd.DataFrame, services: list[str]):
    scores = mad_scores(before, after)
    grouped = scores.groupby(level="service")
    maxima = grouped.max()
    top_means = grouped.agg(lambda values: values.nlargest(MAD_TOP_K).mean())
    rankings = {}
    for name, aggregates in (("mad_max", maxima), ("mad_top3_mean", top_means)):
        ranked = aggregates.reindex(services, fill_value=-np.inf).sort_values(ascending=False, kind="stable")
        rankings[name] = ranked.index.tolist() if not scores.empty else []
    return rankings, len(scores), len(maxima)


def observation_window(frame: pd.DataFrame, injection: int, horizon: int | None):
    """Return the available pre-window, bounded post-window, and recording status."""
    before = frame.loc[frame.index < injection]
    after = frame.loc[frame.index >= injection]
    bounded = after if horizon is None else after.loc[after.index < injection + horizon]
    if before.shape[0] < 2 or after.empty:
        return before, bounded, "invalid_window"
    if horizon is None:
        return before, after, "ok"
    status = "ok" if not bounded.empty and after.index.max() >= injection + horizon - 1 else "incomplete_horizon"
    return before, bounded, status


def transfer_features(frame: pd.DataFrame, injection: int, services: list[str]) -> pd.DataFrame:
    known = frame.columns.get_level_values("metric").isin(METRIC_TYPES)
    if not known.any():
        raise ValueError("The incident has none of the frozen Random Forest metric types.")
    features = extract_service_features(frame.loc[:, known], injection)
    return features.reindex(services, fill_value=0.0)


def prepare_cases(cases, horizon: int | None):
    records, features, heuristic_rankings = [], {}, {}
    for case in cases:
        frame, injection, root, fault, system = load_case(case)
        services = service_names(frame)
        before, after, status = observation_window(frame, injection, horizon)
        unknown = sorted(set(frame.columns.get_level_values("metric")) - set(METRIC_TYPES))
        rankings = {"zscore_nonconst": [], "mad_max": [], "mad_top3_mean": []}
        n_mad_metrics = n_mad_services = 0
        if status == "ok":
            clipped = pd.concat([before, after])
            rankings["zscore_nonconst"] = zscore_nonconst_rank(clipped, injection)
            mad, n_mad_metrics, n_mad_services = mad_rankings(before, after, services)
            rankings.update(mad)
            features[case.case_id] = transfer_features(clipped, injection, services)
        heuristic_rankings[case.case_id] = rankings
        records.append({"case_id": case.case_id, "system": system, "fault_type": fault,
                        "true_root": root, "root_present": root in services, "scenario_group": f"{root}|{fault}",
                        "status": status, "n_pre_rows": len(before), "n_post_rows": len(after),
                        "n_candidates": len(services), "n_mad_metrics": n_mad_metrics,
                        "n_mad_services": n_mad_services, "metric_types_outside_rf": json.dumps(unknown)})
    return pd.DataFrame(records), features, heuristic_rankings


def predict(model, matrices, case_ids):
    positive = list(model.classes_).index(1)
    rankings = {}
    for case_id in case_ids:
        matrix = matrices[case_id]
        scores = model.predict_proba(matrix.to_numpy())[:, positive]
        rankings[case_id] = rank_candidate_scores(matrix.index, scores)
    return rankings


def fit_forest(matrices, roots, training):
    if not training or any(roots[case_id] not in matrices[case_id].index for case_id in training):
        raise ValueError("Each training incident must have exactly one root among its candidates.")
    x = np.concatenate([matrices[case_id].to_numpy() for case_id in training])
    y = np.concatenate([(matrices[case_id].index == roots[case_id]).astype(int) for case_id in training])
    return make_model().fit(x, y)


def cross_validate(incidents, matrices, folds):
    roots = incidents.set_index("case_id")["true_root"]
    rankings = {}
    for fold in folds:
        training = [case_id for case_id in fold["train_case_ids"] if case_id in matrices]
        testing = [case_id for case_id in fold["test_case_ids"] if case_id in matrices]
        if not testing:
            continue
        rankings.update(predict(fit_forest(matrices, roots, training), matrices, testing))
    if rankings.keys() != matrices.keys():
        raise ValueError("A valid incident did not receive an out-of-fold ranking.")
    return rankings


def case_results(incidents, heuristics, forests, horizon):
    rows = []
    for incident in incidents.to_dict("records"):
        case_id = incident["case_id"]
        window_status = incident.pop("status")
        rankings = {**heuristics[case_id], "random_forest": forests.get(case_id, [])}
        for method, ranking in rankings.items():
            if ranking and len(ranking) != incident["n_candidates"]:
                raise ValueError(f"{method} omitted a candidate for {case_id}.")
            status = "no_valid_metrics" if window_status == "ok" and not ranking else window_status
            rows.append({**incident, "observation": horizon, "method": method, "status": status,
                         "window_status": window_status, "predicted_ranking": json.dumps(ranking),
                         "rank_of_true_root": rank_of_root(ranking, incident["true_root"])})
    return pd.DataFrame(rows)


def save_results(output_dir: Path, per_case: pd.DataFrame) -> pd.DataFrame:
    complete = per_case.groupby("case_id")["window_status"].apply(lambda values: values.eq("ok").all())
    per_case["common_recording"] = per_case["case_id"].map(complete)
    summary_parts = []
    for (observation, method), group in per_case.groupby(["observation", "method"], sort=False):
        for name, cohort in (("all_cases", group), ("common_recordings", group.loc[group["common_recording"]])):
            if not cohort.empty:
                summary = summarize(cohort).query("evaluation_set == 'all_cases'")
                summary_parts.append(summary.assign(evaluation_set=name, observation=observation, method=method))
    summary = pd.concat(summary_parts, ignore_index=True)
    per_case.to_csv(output_dir / "per_case.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(summary.query("scope == 'overall'")[
        ["evaluation_set", "observation", "method", "n_cases", "AC@1", "AC@3", "AC@5", "Avg@5"]
    ].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return summary


def verify_data(data_dir: Path, manifest_path: Path, subset: str):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = list_cases(data_dir, subset=subset)
    expected = {"cases.parquet"} | {f"{case.case_id}/{name}" for case in cases
                                    for name in ("metrics.parquet", "inject_time.txt")}
    if (manifest["repo_id"], manifest["revision"], manifest["subset"]) != (DATASET_REPO, DATASET_REVISION, subset):
        raise ValueError(f"Unexpected provenance for {subset}.")
    files = manifest["files"]
    if manifest["n_cases"] != len(cases) or {row["path"] for row in files} != expected or len(files) != len(expected):
        raise ValueError(f"Incomplete or duplicate entries in the {subset} data manifest.")
    for row in files:
        contents = (data_dir / row["path"]).read_bytes()
        if len(contents) != row["bytes"] or hashlib.sha256(contents).hexdigest() != row["sha256"]:
            raise ValueError(f"Data hash mismatch for {subset}/{row['path']}.")
    return cases


def manifest_fields(*data_manifests: Path):
    paths = [PROJECT_ROOT / "docs/OBSERVATION_PROTOCOL.md", *data_manifests,
             *(Path(__file__).parent / name for name in ("observation.py", "data.py", "baselines.py",
                                                         "features.py", "supervised.py", "metrics.py"))]
    return {"dataset_revision": DATASET_REVISION, "model_parameters": RF_PARAMETERS,
            "feature_columns": FEATURE_COLUMNS, "mad_scale": MAD_SCALE, "mad_top_k": MAD_TOP_K,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__, "pandas_version": pd.__version__,
            "normalized_sha256": {path.relative_to(PROJECT_ROOT).as_posix(): hashlib.sha256(
                path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for path in paths}}


def write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def run_windows(cases, output_dir: Path):
    full = prepare_cases(cases, None)
    folds = make_splits(full[0])
    original = json.loads((PROJECT_ROOT / "results/supervised/split_manifest.json").read_text(encoding="utf-8"))
    if folds != original["folds"]:
        raise ValueError("Observation-window study requires the original RE1-OB fold assignments.")
    write_manifest(output_dir / "manifest.json", {**manifest_fields(DEVELOPMENT_MANIFEST), "subset": "RE1-OB",
                   "post_budgets_seconds": HORIZONS, "folds": folds,
                   "case_ids": [case.case_id for case in cases]})
    parts = []
    for horizon in HORIZONS:
        incidents, matrices, heuristics = full if horizon is None else prepare_cases(cases, horizon)
        forests = cross_validate(incidents, matrices, folds)
        parts.append(case_results(incidents, heuristics, forests, str(horizon) if horizon else "full"))
        print(f"Ranked the {horizon or 'full'} post-injection condition.", flush=True)
    save_results(output_dir, pd.concat(parts, ignore_index=True))


def run_transfer(output_dir: Path, *, horizon: int | None = None):
    training_index = DEFAULT_DATA_DIR / "cases.parquet"
    if training_index.read_bytes() != (HOLDOUT_DATA_DIR / "cases.parquet").read_bytes():
        raise ValueError("The development and transfer indexes must be identical at the pinned revision.")
    index = pd.read_parquet(training_index)
    test_ids = sorted(index.loc[index["dataset"].eq("RE1-SS"), "case"])
    incidents, training, _ = prepare_cases(list_cases(), horizon)
    train_ids = sorted(training)
    if not test_ids or set(incidents["case_id"]) & set(test_ids):
        raise ValueError("Sock Shop test cases must be disjoint from the training cases.")
    budget = str(horizon) if horizon is not None else "full"
    write_manifest(output_dir / "manifest.json", {**manifest_fields(DEVELOPMENT_MANIFEST, HOLDOUT_MANIFEST),
                   "train_subset": "RE1-OB",
                   "test_subset": "RE1-SS", "train_case_ids": train_ids, "test_case_ids": test_ids,
                   "observation": budget})
    model = fit_forest(training, incidents.set_index("case_id")["true_root"], train_ids)
    cases = verify_data(HOLDOUT_DATA_DIR, HOLDOUT_MANIFEST, "RE1-SS")
    test_incidents, matrices, heuristics = prepare_cases(cases, horizon)
    forests = predict(model, matrices, matrices)
    save_results(output_dir, case_results(test_incidents, heuristics, forests, budget))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("windows", "transfer"))
    parser.add_argument("--seconds", type=int, choices=(60,), help="Use the first minute for transfer.")
    args = parser.parse_args()
    if args.seconds is not None and args.study != "transfer":
        parser.error("--seconds applies only to the transfer study.")
    cases = verify_data(DEFAULT_DATA_DIR, DEVELOPMENT_MANIFEST, "RE1-OB")
    if args.study == "windows":
        index = pd.read_parquet(DEFAULT_DATA_DIR / "cases.parquet")
        reserve = sorted(index.loc[index["dataset"].eq("RE1-TT"), "case"])
        if not reserve or len(set(reserve)) != len(reserve):
            raise ValueError("The pinned index must include a distinct RE1-TT reservation.")
        write_manifest(OUTPUT_DIR / "reservation.json", {"dataset_revision": DATASET_REVISION,
                       "subset": "RE1-TT", "purpose": "reserved for later evaluation", "case_ids": reserve})
        run_windows(cases, OUTPUT_DIR / "windows")
    else:
        directory = "transfer_60s" if args.seconds == 60 else "transfer"
        run_transfer(OUTPUT_DIR / directory, horizon=args.seconds)


if __name__ == "__main__":
    main()
