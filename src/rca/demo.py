"""Inspect a fresh prediction from a local Train Ticket incident in the browser."""

import argparse
import csv
import io
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
from pyarrow import ArrowException

from rca.data import PROJECT_ROOT, list_cases, load_case, prepare_metrics, service_names
from rca.download import FINAL_DATA_DIR
from rca.features import FEATURE_COLUMNS, METRIC_TYPES
from rca.final import MODEL_PATH
from rca.observation import mad_rankings, observation_window, transfer_features
from rca.sandbox import ShopDrill
from rca.supervised import rank_candidate_scores


MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_UPLOAD_COLUMNS = 1024
MAX_UPLOAD_ROWS = 100_000
MAX_UPLOAD_CELLS = 3_000_000
EVIDENCE_LIMIT = 5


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


def candidate_evidence(model, row, service, score, before, after, injection, *, all_metrics=False):
    base, effects = explain_score(model, row)
    if not np.isclose(base + sum(effects.values()), score):
        raise ValueError("Path contributions do not reproduce the live score.")
    signals = {}
    metrics = METRIC_TYPES if all_metrics else effects
    for metric in sorted(metrics, key=lambda name: -abs(effects.get(name, 0))):
        column = (service, metric)
        if not row[f"{metric}__available"]:
            continue
        trace = pd.concat([before.loc[before.index >= injection - 60, column], after[column]])
        signals[metric] = dict(before=float(before[column].mean()), after=float(after[column].mean()),
                               points=[[int(t - injection), None if pd.isna(v) else float(v)] for t, v in trace.items()])
    return dict(base=base, effects=effects, signals=signals)


def rank_incident(frame, injection, model, *, evidence_limit=0):
    """Rank candidates from telemetry and a start time, without annotations."""
    before, after, status = observation_window(frame, injection, 60)
    record = dict(status=status, pre_rows=len(before), post_rows=len(after))
    if status != "ok":
        return record
    services = service_names(frame)
    matrix = transfer_features(pd.concat([before, after]), injection, services)
    if evidence_limit and not matrix.filter(like="__available").to_numpy().any():
        raise ValueError("No supported metric has enough valid readings on both sides of the incident start.")
    scores = model.predict_proba(matrix.to_numpy())[:, list(model.classes_).index(1)]
    ranking = rank_candidate_scores(matrix.index, scores)
    by_service = dict(zip(matrix.index, scores))
    mad, _, _ = mad_rankings(before, after, services)
    evidence = {
        service: candidate_evidence(model, matrix.loc[service], service, by_service[service],
                                    before, after, injection, all_metrics=bool(evidence_limit))
        for service in ranking[:max(1, evidence_limit)]
    }
    result = dict(**record, ranking=[[s, by_service[s]] for s in ranking], mad=mad["mad_top3_mean"],
                  **evidence[ranking[0]])
    if evidence_limit:
        result.update(evidence=evidence, start=injection)
    return result


def inspect_case(case, model, *, evidence_limit=0):
    frame, injection, root, fault, _ = load_case(case)
    return {**rank_incident(frame, injection, model, evidence_limit=evidence_limit),
            "root": root, "fault": fault, "id": case.case_id}


def read_uploaded_metrics(body, file_format):
    """Read a bounded, unlabeled telemetry table from the local workspace."""
    try:
        if file_format == "csv":
            text = io.StringIO(body.decode("utf-8-sig"), newline="")
            columns = next(csv.reader(text, strict=True))
            rows = None
        else:
            source = parquet.ParquetFile(io.BytesIO(body))
            columns = source.schema_arrow.names
            rows = source.metadata.num_rows
    except (ArrowException, UnicodeError, csv.Error, StopIteration) as exc:
        raise ValueError(f"Choose a readable {file_format.upper()} recording.") from exc

    if not 2 <= len(columns) <= MAX_UPLOAD_COLUMNS or "time" not in columns:
        raise ValueError("Provide a time column and service_metric columns, with at most 1,024 columns in total.")
    if len(set(columns)) != len(columns):
        raise ValueError("Column names must be unique.")
    max_rows = min(MAX_UPLOAD_ROWS, MAX_UPLOAD_CELLS // len(columns))
    if rows is not None and rows > max_rows:
        raise ValueError("The table is too large. Trim it to the incident and its baseline history.")
    try:
        if file_format == "csv":
            text.seek(0)
            frame = pd.read_csv(text, nrows=max_rows + 1, on_bad_lines="error")
            if not isinstance(frame.index, pd.RangeIndex):
                raise ValueError("A row contains more fields than the header.")
        else:
            frame = source.read().to_pandas(ignore_metadata=True)
    except (ArrowException, pd.errors.ParserError, ValueError) as exc:
        raise ValueError("The file could not be read as a table of telemetry measurements.") from exc
    if len(frame) > max_rows:
        raise ValueError("The table is too large. Trim it to the incident and its baseline history.")
    times = pd.to_numeric(frame["time"], errors="coerce")
    if not np.isfinite(times).all() or not (times % 1 == 0).all():
        raise ValueError("The time column must contain whole Unix seconds.")
    return prepare_metrics(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not MODEL_PATH.exists():
        parser.error("Run python -m rca.final to fit the local forest first.")
    model = joblib.load(MODEL_PATH)
    drill = ShopDrill(lambda frame, start: rank_incident(frame, start, model, evidence_limit=EVIDENCE_LIMIT))
    try:
        cases = list_cases(FINAL_DATA_DIR, subset="RE1-TT")
    except FileNotFoundError:
        cases = []
    presentation = PROJECT_ROOT / "presentation"
    site = presentation / "triage"
    sample = cases[0] if cases else None
    static = {
        "/": (site / "index.html", "text/html; charset=utf-8"),
        "/assets/workspace.css": (site / "workspace.css", "text/css; charset=utf-8"),
        "/assets/workspace.js": (site / "workspace.js", "text/javascript; charset=utf-8"),
        "/demo": (presentation / "incident_demo.html", "text/html; charset=utf-8"),
        "/replay": (presentation / "Offline_Demo.html", "text/html; charset=utf-8"),
        "/report": (PROJECT_ROOT / "submission/Final_ML_Report.pdf", "application/pdf"),
    }
    if sample:
        static["/api/sample"] = (sample.directory / "metrics.parquet", "application/octet-stream")

    class Handler(BaseHTTPRequestHandler):
        def send_content(self, content, mime, status=200, attachment=None):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            if attachment:
                self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, data, status=200):
            self.send_content(json.dumps(data, allow_nan=False).encode(), "application/json", status)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in static:
                file, mime = static[path]
                if not file.is_file():
                    self.send_error(404)
                    return
                filename = "incident-001.parquet" if path == "/api/sample" else None
                self.send_content(file.read_bytes(), mime, attachment=filename)
            elif path == "/count":
                self.send_json(len(cases))
            elif path == "/api/recordings":
                self.send_json(dict(count=len(cases), sample_start=sample.inject_time if sample else None))
            elif path == "/api/lab":
                self.send_json(drill.snapshot())
            elif path.startswith(("/incident/", "/api/recordings/")):
                index = path.rsplit("/", 1)[1]
                number = int(index) if len(index) <= 3 and index.isascii() and index.isdecimal() else 0
                if not 1 <= number <= len(cases):
                    self.send_error(404)
                    return
                limit = EVIDENCE_LIMIT if path.startswith("/api/") else 0
                try:
                    self.send_json(inspect_case(cases[number - 1], model, evidence_limit=limit))
                except ValueError as exc:
                    self.send_json(dict(error=str(exc)), 422)
            else:
                self.send_error(404)

        def do_POST(self):
            target = urlsplit(self.path)
            if target.path in {"/api/lab/start", "/api/lab/stop"}:
                if self.headers.get_content_type() != "application/json":
                    self.send_json(dict(error="Start the drill from the investigation workspace."), 415)
                    return
                length = self.headers.get("Content-Length", "")
                if not length.isascii() or not length.isdecimal() or len(length) > 3 or not 0 < int(length) <= 100:
                    self.send_json(dict(error="Invalid drill request."), 400)
                    return
                try:
                    self.connection.settimeout(3)
                    request = json.loads(self.rfile.read(int(length)))
                    if not isinstance(request, dict):
                        raise ValueError("Invalid drill request.")
                    if target.path.endswith("/start"):
                        drill.start(request.get("target"))
                    else:
                        drill.stop()
                    self.send_json(drill.snapshot(), 202)
                except (ValueError, TimeoutError) as exc:
                    self.send_json(dict(error=str(exc)), 422)
                return
            if target.path != "/api/analyze":
                self.send_error(404)
                return
            if self.headers.get_content_type() != "application/octet-stream":
                self.send_json(dict(error="Send the recording as a CSV or Parquet file."), 415)
                return
            query = parse_qs(target.query)
            file_format = query.get("format", [""])[0]
            start = query.get("start", [""])[0]
            length_field = self.headers.get("Content-Length", "")
            if file_format not in {"csv", "parquet"} or not start.isascii() or not start.isdecimal() or len(start) > 10:
                self.send_json(dict(error="Choose a CSV or Parquet file and enter its start time in Unix seconds."), 400)
                return
            if not length_field.isascii() or not length_field.isdecimal() or len(length_field) > 12:
                self.send_json(dict(error="A valid upload size is required."), 400)
                return
            length = int(length_field)
            if length > MAX_UPLOAD_BYTES or length == 0:
                self.send_json(dict(error="Choose a file larger than 0 bytes and no larger than 12 MB."), 413)
                return
            try:
                self.connection.settimeout(15)
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("The upload was incomplete. Try selecting the file again.")
                metrics = read_uploaded_metrics(body, file_format)
                result = rank_incident(metrics, int(start), model, evidence_limit=EVIDENCE_LIMIT)
                self.send_json(result)
            except (ValueError, TimeoutError) as exc:
                self.send_json(dict(error=str(exc)), 422)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"First-minute localization demo: {url} (Ctrl+C to close)", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            drill.stop()


if __name__ == "__main__":
    main()
