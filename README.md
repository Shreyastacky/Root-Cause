# Root Cause Localization in Microservices

When one service in a microservice application breaks, the services that call
it often look worse than the service that actually failed. This project ranks
the services of an application so that the real root cause comes out on top.

We train a Random Forest on per-service features taken from the first 60
seconds after a fault starts. The model is trained on Online Boutique only and
then tested on Train Ticket, an application it never saw during training.

| Method (Train Ticket, 125 cases, 64 candidates each) | Top 1 | Top 3 | Top 5 |
|:-----------------------------------------------------|------:|------:|------:|
| Random Forest                                        |    92 |   113 |   118 |
| Median/MAD, mean of top three metrics                |    83 |   107 |   115 |
| Nonconstant z-score                                  |    80 |   113 |   120 |

The forest gets 9 more cases right at top 1 than the MAD baseline. When the
25 fault scenarios are bootstrapped, the 95% interval for that gap is -6.4 to
+20.0 percentage points, so with 125 cases the difference is not conclusive.

## Data

We use the RE1 part of the [RCAEval](https://github.com/phamquiluan/RCAEval)
benchmark (Pham et al., WWW 2025), downloaded from
[Hugging Face](https://huggingface.co/datasets/phamquiluan/RCAEval). Each case
has a metrics file and the time the fault was injected.

| Application    | Cases | Used for                 |
|:---------------|------:|:-------------------------|
| Online Boutique|   125 | training and development |
| Sock Shop      |   125 | transfer check           |
| Train Ticket   |   125 | final test only          |

Two Online Boutique cases cannot be scored because their recordings have no
rows before or after the fault time. They are counted as misses. The fault
types are CPU, memory, disk, network delay and packet loss, 25 cases each.
Details of the file format are in [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).

Raw data is not stored in this repository.

## Method

For every service we take 8 metrics (CPU, memory, load, workload, errors and
three latency measures) and compute 6 numbers per metric by comparing the
minute after the fault with the history before it: whether the metric is
available, the log shift in level, the relative shift, the log ratio of
spreads, whether it was constant before, and whether it went from zero to
nonzero. That gives 48 features per service.
Service names are never given to the model. During training the injected
service is labelled 1 and every other service 0, and at test time the services
of a case are sorted by the forest's score.

Forest settings: 300 trees, max depth 6, min samples per leaf 3, `sqrt`
features, `class_weight="balanced_subsample"`, seed 42.

Development used 5-fold grouped cross-validation on Online Boutique, where all
repeats of the same root service and fault type stay in the same fold. The
Train Ticket setup was fixed in [docs/FINAL_PROTOCOL.md](docs/FINAL_PROTOCOL.md)
before its telemetry was opened.

## Results during development

Online Boutique, grouped cross-validation, 123 scorable cases:

| Method              | AC@1   | AC@3   | AC@5    | Avg@5  |
|:--------------------|:-------|:-------|:--------|:-------|
| Random Forest (OOF) | 91.87% | 95.93% | 99.19%  | 96.10% |
| Original z-score    | 50.41% | 89.43% | 95.12%  | 82.11% |
| Nonconstant z-score | 77.24% | 91.87% | 100.00% | 90.73% |

On Sock Shop, with the forest trained only on Online Boutique and 60 seconds
of data, the forest ranked the root first in 119 of 125 cases. The MAD
baseline got 118 and the nonconstant z-score got 111.

More detail:

- [Supervised baseline](docs/SUPERVISED_BASELINE.md)
- [Robustness checks](docs/ROBUSTNESS_AUDIT.md): what the forest learns when
  features are removed or a root service is held out
- [Observation windows and Sock Shop](docs/OBSERVATION_RESULTS.md)
- [Failure analysis](docs/failure_analysis.md)
- [Related work](docs/related_work.md)

The notebooks in `notebooks/` have saved outputs, and HTML copies are in
`results/`.

### Why the plain z-score fails

In `re1ob_adservice_cpu_3`, the `frontend` error metric was exactly 0 before
the fault and averaged 0.0019 after. Dividing by a standard deviation of zero
gave it a score of 190,386, far above the real root's CPU jump (score 893).
Ignoring metrics that were constant before the fault fixes most of these
cases, which is the nonconstant z-score in the tables.

![Zero-variance example](results/fig_zero_variance_artifact.png)

A second problem is that callers can look louder than the root. In
`re1ob_productcatalogservice_loss_3`, the caller `checkoutservice` scores about
11 times higher than the service where packet loss was injected.

![Caller louder than the root](results/fig_victim_louder_than_culprit.png)

## Running it

Python 3.11 on Windows, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m rca.download --subset RE1-OB
.\.venv\Scripts\python.exe -m rca.download --subset RE1-TT
.\.venv\Scripts\python.exe -m rca.final
.\.venv\Scripts\python.exe scripts/verify_final.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Outputs of the final run (per-case rankings, summary tables, figures and the
fitted model) go to `results/final/`.

To rank the services in your own metrics file:

```powershell
.\.venv\Scripts\python.exe -m rca.predict metrics.parquet --start TIMESTAMP
```

The file needs a numeric `time` column and RCAEval-style `service_metric`
columns. `TIMESTAMP` is the Unix time when the fault started.

### Demo

Double-click `Run Demo.cmd` and open `http://127.0.0.1:8765/`. The demo can
replay the Train Ticket cases, score an uploaded file, or run a small local
shop (three HTTP services) where you inject CPU stress into one service and
watch the model rank them. `presentation/Offline_Demo.html` shows the saved
Train Ticket predictions without needing Python.

## Limitations

- The fault start time is given to the model. Detecting when an incident
  starts is not part of this project.
- Every case has exactly one injected root service.
- The benchmark faults are injected in lab conditions, so results on real
  production incidents may be different.

## Citation

Luan Pham, Hongyu Zhang, Huong Ha, Flora Salim, and Xiuzhen Zhang. 2025.
RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with
Telemetry Data. Companion Proceedings of the ACM Web Conference 2025.
https://doi.org/10.1145/3701716.3715290

The dataset is MIT licensed. The code here is our own.
