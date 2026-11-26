"""Verify the final tables independently and export the offline classroom replay."""

import json

import joblib
import pandas as pd

from rca.data import PROJECT_ROOT, list_cases
from rca.demo import inspect_case
from rca.download import FINAL_DATA_DIR
from rca.final import FINAL_DIR, MODEL_PATH
from verify_observation import verify


def main():
    verify("final", FINAL_DATA_DIR, output=FINAL_DIR)
    model = joblib.load(MODEL_PATH)
    saved = pd.read_csv(FINAL_DIR / "per_case.csv").set_index(["case_id", "method"])
    replay = []
    for case in list_cases(FINAL_DATA_DIR, subset="RE1-TT"):
        record = inspect_case(case, model)
        for method, ranking in [("random_forest", [s for s, _ in record.get("ranking", [])]),
                                ("mad_top3_mean", record.get("mad", []))]:
            assert ranking == json.loads(saved.loc[(case.case_id, method), "predicted_ranking"])
        replay.append(record)
    page = (PROJECT_ROOT / "presentation/incident_demo.html").read_text(encoding="utf-8")
    payload = json.dumps(replay, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    page = page.replace("<!--REPLAY-->", '<script id="replay" type="application/json">' + payload + '</script>')
    (PROJECT_ROOT / "presentation/Offline_Demo.html").write_text(page, encoding="utf-8")
    print(f"Replayed and verified {len(replay)} incident rankings and score decompositions.")


if __name__ == "__main__":
    main()
