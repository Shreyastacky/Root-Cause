# Root Cause Localization in Microservices

Given the known start of a fault, rank services using the next 60 seconds of
telemetry. A Random Forest trained on 123 Online Boutique incidents ranked the
injected service **first in 92/125** reserved Train Ticket cases and **in the
top three in 113/125**. Each test case had 64 candidates. A median-based rule
got 83 first-place hits. Nonconstant z-score tied the forest at top three.

## Final evaluation

Open the [final report](../submission/Final_ML_Report.pdf), [editable Word report](../submission/Final_ML_Report.docx),
[final slide deck](../presentation/Final_Evaluation.pptx), [offline demo](../presentation/Offline_Demo.html)
or [viva walkthrough](../docs/TEACHER_WALKTHROUGH.md).

- Double-click **Run Demo.cmd** at the project root to open the local website.
  Select **Live shop lab → CPU stress · Catalog → Run fault drill** to start the
  three HTTP services, collect a healthy baseline, and measure the first minute
  after the fault. The saved forest ranks the services from measured telemetry.
- **Benchmark recordings** scores the Train Ticket cases. **Analyze your telemetry**
  accepts a compatible CSV or Parquet and a known start time. Close the terminal
  to stop the server.
- On another computer, open **presentation/Offline_Demo.html** in any modern
  browser. All 125 verified predictions and the plotted signals are embedded.
- Rehearse **001** (forest correct, MAD misses) and **008** (forest misses,
  MAD correct). Reveal the annotation after examining the ranking and CPU trace.
- The teacher walkthrough is in **docs/TEACHER_WALKTHROUGH.md**. The earlier
  PowerPoints (presentation/milestones/) and notebooks document prior milestones. Use **Final_Evaluation.pptx**
  for the final talk.

### Reproduce the final result

From the project root in Windows PowerShell, use Python 3.11 and the environment
shown below. If you already have the local environment, skip the first two lines.
The full submission ZIP includes the three metric datasets. The two download
commands are needed only if the corresponding raw data are missing.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m rca.download --subset RE1-OB
.\.venv\Scripts\python.exe -m rca.download --subset RE1-TT
.\.venv\Scripts\python.exe -m rca.final
.\.venv\Scripts\python.exe scripts/verify_final.py
.\.venv\Scripts\python.exe scripts/analyze_final.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The fixed protocol is in **docs/FINAL_PROTOCOL.md**. Case rankings, data hashes,
paired comparisons, summary tables, figures and the fitted forest are in
**results/final/**. The procedure below records the earlier development studies.

To score an unlabeled file, run `python -m rca.predict metrics.parquet --start TIMESTAMP`
in the project environment, replacing TIMESTAMP with the known Unix start time.
The file needs a numeric time column and RCAEval-format service_metric columns.
The predictor reads no benchmark index or root annotation.
