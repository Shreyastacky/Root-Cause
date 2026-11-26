"""Inspect a fresh prediction from a local Train Ticket incident in the browser."""

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd

from rca.data import PROJECT_ROOT, list_cases, load_case, service_names
from rca.download import FINAL_DATA_DIR
from rca.features import FEATURE_COLUMNS
from rca.final import MODEL_PATH
from rca.observation import mad_rankings, observation_window, transfer_features
from rca.supervised import rank_candidate_scores


def explain_score(model, row):
    """Sum parent-to-child changes on each actual decision path, by metric."""
    baseline = 0.
    effects = {}
    sample = row.to_numpy(dtype=np.float32)
    positive = list(model.classes_).index(1)
    for estimator in model.estimators_:
        tree = estimator.tree_
        counts = tree.value[:, 0, :]
        fractions = counts[:, positive] / counts.sum(axis=1)
        node = 0
        baseline += fractions[node]
        while tree.children_left[node] != tree.children_right[node]:
            feature = tree.feature[node]
            child = tree.children_left[node] if sample[feature] <= tree.threshold[node] else tree.children_right[node]
            metric = FEATURE_COLUMNS[feature].split("__")[0]
            effects[metric] = effects.get(metric, 0.) + fractions[child] - fractions[node]
            node = child
    n = len(model.estimators_)
    return baseline / n, {key: value / n for key, value in effects.items()}


def rank_incident(frame, injection, model):
    """Rank candidates from telemetry and a start time, without annotations."""
    before, after, status = observation_window(frame, injection, 60)
    record = dict(status=status, pre_rows=len(before), post_rows=len(after))
    if status != "ok":
        return record
    services = service_names(frame)
    matrix = transfer_features(pd.concat([before, after]), injection, services)
    scores = model.predict_proba(matrix.to_numpy())[:, list(model.classes_).index(1)]
    ranking = rank_candidate_scores(matrix.index, scores)
    by_service = dict(zip(matrix.index, scores))
    first = ranking[0]
    base, effects = explain_score(model, matrix.loc[first])
    if not np.isclose(base + sum(effects.values()), by_service[first]):
        raise ValueError("Path contributions do not reproduce the live score.")
    mad, _, _ = mad_rankings(before, after, services)
    signals = {}
    for metric in sorted(effects, key=lambda name: -abs(effects[name])):
        column = (first, metric)
        if column not in frame or not matrix.loc[first, f"{metric}__available"]:
            continue
        trace = pd.concat([before.loc[before.index >= injection - 60, column], after[column]])
        signals[metric] = dict(before=float(before[column].mean()), after=float(after[column].mean()),
                               points=[[int(t - injection), None if pd.isna(v) else float(v)] for t, v in trace.items()])
    return dict(**record, ranking=[[s, by_service[s]] for s in ranking], mad=mad["mad_top3_mean"],
                base=base, effects=effects, signals=signals)


def inspect_case(case, model):
    frame, injection, root, fault, _ = load_case(case)
    return {**rank_incident(frame, injection, model), "root": root, "fault": fault, "id": case.case_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not MODEL_PATH.exists():
        parser.error("Run python -m rca.final to fit the local forest first.")
    model = joblib.load(MODEL_PATH)
    cases = list_cases(FINAL_DATA_DIR, subset="RE1-TT")
    page = (PROJECT_ROOT / "presentation/incident_demo.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                content, mime = page, "text/html; charset=utf-8"
            elif path == "/count":
                content, mime = str(len(cases)).encode(), "application/json"
            elif path.startswith("/incident/") and path[10:].isascii() and path[10:].isdecimal():
                number = int(path[10:])
                if not 1 <= number <= len(cases):
                    self.send_error(404)
                    return
                content = json.dumps(inspect_case(cases[number - 1], model), allow_nan=False).encode()
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"First-minute localization demo: {url} (Ctrl+C to close)", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
