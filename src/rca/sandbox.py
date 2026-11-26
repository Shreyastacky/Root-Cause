"""A small local shop with real HTTP calls and a bounded CPU fault drill."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


SERVICES = ("checkout", "catalog", "inventory")
TARGETS = SERVICES[1:]
BASELINE_SECONDS = 12
OBSERVATION_SECONDS = 60


def read_json(url):
    with urlopen(url, timeout=2) as response:
        return json.load(response)


def serve_worker(service, catalog=None, inventory=None):
    lock = threading.Lock()
    timings = []
    last_sample = time.monotonic(), time.process_time()
    fault_thread = None
    item = {"id": "field-notes", "name": "Field Notes", "price": 149, "available": 8}

    def stress_cpu():
        end = time.monotonic() + OBSERVATION_SECONDS + 3
        while time.monotonic() < end:
            until = time.monotonic() + .035
            nonce = b"catalogue"
            while time.monotonic() < until:
                nonce = hashlib.sha256(nonce).digest()
            time.sleep(.015)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, payload, status=200):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            nonlocal fault_thread
            if self.path != "/fault" or service not in TARGETS:
                self.send_error(404)
                return
            with lock:
                if not fault_thread or not fault_thread.is_alive():
                    fault_thread = threading.Thread(target=stress_cpu, daemon=True)
                    fault_thread.start()
            self.respond({"start": int(time.time())})

        def do_GET(self):
            nonlocal last_sample
            if self.path == "/metrics":
                with lock:
                    wall, cpu = time.monotonic(), time.process_time()
                    previous_wall, previous_cpu = last_sample
                    last_sample = wall, cpu
                    batch = timings[:]
                    timings.clear()
                elapsed = [seconds for seconds, _ in batch]
                p90 = statistics.quantiles(elapsed, n=10, method="inclusive")[8] if len(elapsed) > 1 else next(iter(elapsed), None)
                self.respond({"cpu": 100 * (cpu - previous_cpu) / max(wall - previous_wall, .001),
                              "workload": len(batch), "error": sum(error for _, error in batch) / max(1, len(batch)),
                              "latency": statistics.mean(elapsed) if elapsed else None,
                              "latency-50": statistics.median(elapsed) if elapsed else None,
                              "latency-90": p90})
                return
            expected_path = {"checkout": "/checkout", "catalog": "/item", "inventory": "/stock"}[service]
            if self.path != expected_path:
                self.send_error(404)
                return
            started = time.perf_counter()
            status = 200
            try:
                if service == "checkout":
                    product = read_json(f"{catalog}/item")
                    stock = read_json(f"{inventory}/stock")
                    payload = {**product, **stock}
                elif service == "catalog":
                    payload = {key: item[key] for key in ("id", "name", "price")}
                else:
                    payload = {"available": item["available"]}
            except (HTTPError, URLError, TimeoutError):
                status, payload = 503, {"error": "Checkout could not reach a dependency."}
            with lock:
                timings.append((time.perf_counter() - started, status >= 400))
            self.respond(payload, status)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        # Closing the parent service also closes this worker's stdin on every platform.
        def stop_on_parent_exit():
            sys.stdin.read()
            server.shutdown()

        threading.Thread(target=stop_on_parent_exit, daemon=True).start()
        print(server.server_port, flush=True)
        server.serve_forever()


class ShopDrill:
    """Run one experiment at a time and pass its measured telemetry to the fitted model."""

    def __init__(self, score):
        self.score = score
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.state = {"phase": "idle", "points": [], "checkout": None}

    def snapshot(self):
        with self.lock:
            return {**self.state, "points": self.state["points"][:]}

    def update(self, **fields):
        with self.lock:
            self.state.update(fields)

    def start(self, target):
        if target not in TARGETS:
            raise ValueError("Choose Catalog or Inventory for the CPU fault.")
        with self.lock:
            if self.state["phase"] in {"starting", "baseline", "observing", "scoring", "stopping"}:
                raise ValueError("A fault drill is already running.")
            self.cancel.clear()
            self.state = {"phase": "starting", "points": [], "checkout": None}
        threading.Thread(target=self.run, args=(target,), daemon=True).start()

    def stop(self):
        with self.lock:
            if self.state["phase"] in {"starting", "baseline", "observing", "scoring"}:
                self.state["phase"] = "stopping"
                self.cancel.set()

    def run(self, target):
        import pandas as pd

        from rca.data import prepare_metrics

        processes, addresses, points = [], {}, []
        outcome = {"phase": "cancelled"}
        try:
            for service in ("catalog", "inventory", "checkout"):
                if self.cancel.is_set():
                    return
                args = [sys.executable, "-m", "rca.sandbox", service]
                if service == "checkout":
                    args += [addresses["catalog"], addresses["inventory"]]
                process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=subprocess.DEVNULL, text=True,
                                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                processes.append(process)
                addresses[service] = f"http://127.0.0.1:{int(process.stdout.readline())}"

            if self.cancel.is_set():
                return
            self.update(phase="baseline", elapsed=0)
            start = None
            tick = math.ceil(time.time())
            while not self.cancel.wait(max(0, tick - time.time())):
                timestamp = int(time.time())
                if start is None and len(points) >= BASELINE_SECONDS:
                    request = Request(f"{addresses[target]}/fault", method="POST", data=b"")
                    with urlopen(request, timeout=2) as response:
                        start = json.load(response)["start"]
                    timestamp = start
                    self.update(phase="observing", start=start, elapsed=0)

                for _ in range(3):
                    began = time.perf_counter()
                    try:
                        receipt = read_json(f'{addresses["checkout"]}/checkout')
                        checkout = {**receipt, "latency_ms": 1000 * (time.perf_counter() - began)}
                    except (HTTPError, URLError, TimeoutError):
                        checkout = {"error": "A checkout request failed."}
                    if self.cancel.wait(.17):
                        return

                row = {"time": timestamp}
                for service in SERVICES:
                    values = read_json(f"{addresses[service]}/metrics")
                    row.update({f"{service}_{key}": value for key, value in values.items()})
                points.append(row)
                elapsed = min(OBSERVATION_SECONDS, timestamp - start + 1) if start else len(points)
                self.update(points=points[:], checkout=checkout, elapsed=elapsed)

                if start is not None and elapsed >= OBSERVATION_SECONDS:
                    self.update(phase="scoring")
                    result = self.score(prepare_metrics(pd.DataFrame(points)), start)
                    if result["status"] != "ok":
                        raise ValueError("The collected recording did not contain the required observation window.")
                    outcome = {"phase": "done", "result": {**result, "root": target, "fault": "CPU stress"}}
                    break
                tick = timestamp + 1
        except (OSError, ValueError) as exc:
            outcome = {"phase": "failed", "error": f"The drill could not finish. {exc}"}
        finally:
            for process in processes:
                process.stdin.close()
            for process in processes:
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait()
                process.stdout.close()
            with self.lock:
                self.state.update({"phase": "cancelled"} if self.cancel.is_set() else outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=SERVICES)
    parser.add_argument("catalog", nargs="?")
    parser.add_argument("inventory", nargs="?")
    options = parser.parse_args()
    serve_worker(options.service, options.catalog, options.inventory)
