"""Independently check observation boundaries, MAD rankings, and saved summaries."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/observation"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(study, data_dir, *, output=None):
    output = RESULTS / study if output is None else output
    manifest = read_json(output / "manifest.json")
    for name, digest in manifest["normalized_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest, name
    per_case = pd.read_csv(output / "per_case.csv", dtype={"observation": str})
    index = pd.read_parquet(data_dir / "cases.parquet").set_index("case")
    subset = "RE1-OB" if study == "windows" else manifest["test_subset"]
    case_ids = set(index.index[index["dataset"].eq(subset)])
    assert set(per_case.case_id) == case_ids
    budgets = {"60", "180", "300", "full"} if study == "windows" else {manifest["observation"]}
    assert set(per_case.observation) == budgets
    assert not per_case.duplicated(["case_id", "observation", "method"]).any()
    mad_rankings = zscore_rankings = 0
    for case_id, rows in per_case.groupby("case_id"):
        case = index.loc[case_id]
        raw = pd.read_parquet(data_dir / case_id / "metrics.parquet")
        before = raw.loc[raw.time < case.inject_time]
        after = raw.loc[raw.time >= case.inject_time]
        candidates = {column.rsplit("_", 1)[0] for column in raw if column != "time"}
        assert rows.true_root.eq(case.root_cause_service).all() and rows.fault_type.eq(case.fault).all()
        assert rows.root_present.eq(case.root_cause_service in candidates).all()
        assert rows.common_recording.eq(rows.window_status.eq("ok").all()).all()
        assert set(rows.observation) == budgets
        for budget, group in rows.groupby("observation"):
            assert set(group.method) == {"zscore_nonconst", "mad_max", "mad_top3_mean", "random_forest"}
            cutoff = None if budget == "full" else case.inject_time + int(budget)
            bounded = after if cutoff is None else after.loc[after.time < cutoff]
            status = "ok"
            if len(before) < 2 or after.empty:
                status = "invalid_window"
            elif cutoff is not None and (bounded.empty or after.time.max() < cutoff - 1):
                status = "incomplete_horizon"
            assert group.window_status.eq(status).all()
            assert group.n_pre_rows.eq(len(before)).all() and group.n_post_rows.eq(len(bounded)).all()
            scores = {name: [] for name in candidates}
            zscores = dict.fromkeys(candidates, -np.inf)
            if status == "ok":
                for column in raw.drop(columns="time"):
                    pre, post = before[column].to_numpy(), bounded[column].to_numpy()
                    pre, post = pre[np.isfinite(pre)], post[np.isfinite(post)]
                    if len(pre) < 2 or len(post) < 1:
                        continue
                    service = column.rsplit("_", 1)[0]
                    std = np.std(pre, ddof=1)
                    if std > 0:
                        z = abs(np.mean(post) - np.mean(pre)) / (std + 1e-8)
                        zscores[service] = max(zscores[service], z)
                    center = np.median(pre)
                    mad = np.median(np.abs(pre - center))
                    if mad > 0:
                        score = abs(np.median(post) - center) / (1.4826 * mad)
                        if np.isfinite(score):
                            scores[service].append(score)
            n_scored = sum(bool(values) for values in scores.values())
            assert group.n_mad_metrics.eq(sum(map(len, scores.values()))).all()
            assert group.n_mad_services.eq(n_scored).all()
            for row in group.itertuples(index=False):
                ranking = json.loads(row.predicted_ranking)
                expected_status = status
                if status == "ok" and row.method == "zscore_nonconst":
                    assert ranking == sorted(zscores, key=lambda name: (-zscores[name], name)), (case_id, budget)
                    zscore_rankings += 1
                if status == "ok" and row.method.startswith("mad_"):
                    k = 1 if row.method == "mad_max" else 3
                    aggregates = {name: np.mean(sorted(values, reverse=True)[:k]) if values else -np.inf
                                  for name, values in scores.items()}
                    expected = sorted(aggregates, key=lambda name: (-aggregates[name], name)) if n_scored else []
                    assert ranking == expected, (case_id, budget, row.method)
                    expected_status = "ok" if n_scored else "no_valid_metrics"
                    mad_rankings += 1
                assert row.status == expected_status
                if row.status == "ok":
                    assert len(ranking) == len(candidates) and set(ranking) == candidates
                else:
                    assert not ranking
                rank = ranking.index(row.true_root) + 1 if row.true_root in ranking else np.inf
                assert rank == row.rank_of_true_root

    summary = pd.read_csv(output / "summary.csv", dtype={"observation": str})
    for row in summary.to_dict("records"):
        group = per_case.loc[per_case.observation.eq(row["observation"]) & per_case.method.eq(row["method"])]
        if row["evaluation_set"] == "common_recordings":
            group = group.loc[group.common_recording]
        if row["scope"] == "fault_type":
            group = group.loc[group.fault_type.eq(row["fault_type"])]
        assert len(group) == row["n_cases"] and group.status.eq("ok").sum() == row["n_evaluable"]
        metrics = [group.rank_of_true_root.le(k).mean() for k in range(1, 6)]
        assert np.allclose(metrics, [row[f"AC@{k}"] for k in range(1, 6)])
        assert np.isclose(np.mean(metrics), row["Avg@5"])

    if study == "windows":
        original = pd.read_csv(ROOT / "results/supervised/per_case.csv").set_index(["case_id", "method"])
        comparable = per_case.loc[per_case.observation.eq("full") & per_case.method.isin(
            ["random_forest", "zscore_nonconst"])]
        for row in comparable.itertuples(index=False):
            assert row.predicted_ranking == original.loc[(row.case_id, row.method), "predicted_ranking"]
        assert manifest["folds"] == read_json(ROOT / "results/supervised/split_manifest.json")["folds"]
    else:
        train_ids = set(manifest["train_case_ids"])
        test_ids = set(manifest["test_case_ids"])
        incidents = pd.read_csv(ROOT / "results/supervised/incidents.csv")
        assert train_ids == set(incidents.loc[incidents.status.eq("ok"), "case_id"])
        assert test_ids == case_ids and train_ids.isdisjoint(test_ids)
        reserve = set(read_json(RESULTS / "reservation.json")["case_ids"])
        assert reserve == set(index.index[index.dataset.eq("RE1-TT")])
        if subset == "RE1-TT":
            assert reserve == test_ids and reserve.isdisjoint(train_ids)
        else:
            assert reserve.isdisjoint(train_ids | test_ids)

    print(f"{study}: checked {len(per_case)} case/method rows, {zscore_rankings} z-score rankings, {mad_rankings} MAD rankings, "
          f"and {len(summary)} summary rows.")


if __name__ == "__main__":
    verify("windows", ROOT / "data/raw")
    verify("transfer", ROOT / "data/holdout/re1-ss")
    verify("transfer_60s", ROOT / "data/holdout/re1-ss")
