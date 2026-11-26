"""Run the frozen first-minute Train Ticket evaluation and save the fitted forest."""

import json
from pathlib import Path

import joblib

from rca.data import DEFAULT_DATA_DIR, PROJECT_ROOT
from rca.download import DATASET_REVISION, FINAL_DATA_DIR, FINAL_DATA_MANIFEST
from rca.observation import (DEVELOPMENT_MANIFEST, OUTPUT_DIR, case_results, fit_forest,
                             manifest_fields, predict, prepare_cases, save_results,
                             verify_data, write_manifest)


FINAL_DIR = PROJECT_ROOT / "results/final"
MODEL_PATH = FINAL_DIR / "forest_60s.joblib"


def main():
    development = verify_data(DEFAULT_DATA_DIR, DEVELOPMENT_MANIFEST, "RE1-OB")
    reserved = json.loads((OUTPUT_DIR / "reservation.json").read_text())
    cases = verify_data(FINAL_DATA_DIR, FINAL_DATA_MANIFEST, "RE1-TT")
    ids = [case.case_id for case in cases]
    if (ids != reserved["case_ids"] or reserved["dataset_revision"] != DATASET_REVISION
            or len(ids) != 125 or set(ids).intersection(c.case_id for c in development)):
        raise ValueError("Final cases must match the disjoint 125-case reservation.")
    if (DEFAULT_DATA_DIR / "cases.parquet").read_bytes() != (FINAL_DATA_DIR / "cases.parquet").read_bytes():
        raise ValueError("Training and test indexes must match.")
    train_meta, train_features, _ = prepare_cases(development, 60)
    train_ids = sorted(train_features)
    model = fit_forest(train_features, train_meta.set_index("case_id").true_root, train_ids)
    manifest = manifest_fields(DEVELOPMENT_MANIFEST, FINAL_DATA_MANIFEST,
                               PROJECT_ROOT / "docs/FINAL_PROTOCOL.md", Path(__file__).resolve())
    write_manifest(FINAL_DIR / "manifest.json", {**manifest, "train_subset": "RE1-OB",
                   "test_subset": "RE1-TT", "observation": "60", "train_case_ids": train_ids,
                   "training_rows": sum(map(len, train_features.values())), "test_case_ids": ids})
    metadata, matrices, heuristics = prepare_cases(cases, 60)
    forests = predict(model, matrices, matrices)
    save_results(FINAL_DIR, case_results(metadata, heuristics, forests, "60"))
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"Saved first-minute model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
