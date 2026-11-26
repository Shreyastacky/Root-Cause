# Observation windows and Sock Shop transfer results

These measurements predate the final application test. The subsequent
[final evaluation](TEACHER_WALKTHROUGH.md) used the reserved Train Ticket cases.

The [fixed protocol](OBSERVATION_PROTOCOL.md) compares four service rankers
using RCAEval metrics and known injection times. AC@1 is the fraction of
incidents whose annotated root service ranks first. AC@3 and AC@5 use the
first three and five ranks. Avg@5 averages AC@1 through AC@5.

## Online Boutique observation windows

All four conditions use the same 123 evaluable incidents. The full pre-injection
history is available at every cutoff. Each Random Forest uses the original
scenario-grouped folds, fitted on telemetry clipped to the corresponding
budget. The table reports AC@1.

| Method | 60 s | 180 s | 300 s | Full record |
| --- | ---: | ---: | ---: | ---: |
| Nonconstant z-score | 82.93% | 82.93% | 80.49% | 77.24% |
| MAD max | 83.74% | 84.55% | 85.37% | 86.18% |
| MAD top 3 mean | 84.55% | 86.99% | 86.99% | 87.80% |
| Random Forest | 91.87% | 95.12% | 91.06% | 91.87% |

The 60-second forest gets 113 incidents right, the same count as the full-record
forest. Five incidents move into first place and five move out. At 180 seconds,
five move into first place and one moves out. The net gain comes from packet
loss (19/25 correct versus 16/25) and delay (24/25 versus 23/25). The 60- and
180-second conditions have the same Avg@5 of 97.07%. All three budgets were
evaluated on previously examined data, so the 180-second result is exploratory.

With two invalid recordings counted as misses, the forest's top-one scores are
90.40%, 93.60%, 89.60%, and 90.40%, respectively. The full-record MAD top-three
mean improves AC@1 over the nonconstant z-score by 13 incidents (108 versus 95).
Its AC@5 is 98.37% versus 100% for z-score. At each cutoff, MAD leaves one
service at the bottom without a usable metric in 50 incidents. Every eligible
incident has at least one service MAD can score.

[All cutoffs and fault-level scores](../results/observation/windows/summary.csv) ·
[Per-incident ranks and window sizes](../results/observation/windows/per_case.csv) ·
[Split and input manifest](../results/observation/windows/manifest.json)

## Sock Shop transfer

One full-record forest trained on all 123 evaluable Online Boutique cases and
was applied to all 125 Sock Shop cases without target-app training. All test
recordings had valid windows and contained the annotated root among the
candidates. Their metric types fit the existing 48-feature schema.

| Method | Top-one hits | AC@1 | AC@3 | AC@5 | Avg@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nonconstant z-score | 106/125 | 84.80% | 99.20% | 99.20% | 95.84% |
| MAD max | 110/125 | 88.00% | 100.00% | 100.00% | 97.12% |
| MAD top 3 mean | 111/125 | 88.80% | 99.20% | 100.00% | 97.12% |
| Random Forest | 116/125 | 92.80% | 100.00% | 100.00% | 98.08% |

The forest's nine top-one misses are all packet loss (five) or network delay
(four). It gets 20/25 packet-loss cases right and 21/25 delay cases right. Both
MAD aggregations get 22/25 delay cases right. This is a single cross-application
comparison within the same benchmark suite and fault families.

[Overall and fault-level scores](../results/observation/transfer/summary.csv) ·
[Per-incident ranks](../results/observation/transfer/per_case.csv) ·
[Training and test manifest](../results/observation/transfer/manifest.json) ·
[Sock Shop data provenance](../results/observation/re1_ss_data_manifest.json)

## Sock Shop transfer using the first minute

The [first-minute comparison](PROJECT_PLAN.md) fits the fixed forest on Online
Boutique using the first 60 seconds after the fault and scores every method on
the same window in Sock Shop. All 125 Sock Shop cases have usable windows.
Each method can also use the complete pre-fault history.

| Method | Top-one hits | AC@1 | AC@3 | AC@5 | Avg@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nonconstant z-score | 111/125 | 88.80% | 98.40% | 100.00% | 97.12% |
| MAD max | 116/125 | 92.80% | 99.20% | 99.20% | 97.92% |
| MAD top 3 mean | 118/125 | 94.40% | 99.20% | 99.20% | 98.24% |
| Random Forest | 119/125 | 95.20% | 100.00% | 100.00% | 98.72% |

Top-one hits by fault type, out of 25 each:

| Fault type | Nonconstant z-score | MAD top 3 mean | Random Forest |
| --- | ---: | ---: | ---: |
| CPU stress | 25 | 25 | 25 |
| Network delay | 21 | 22 | 22 |
| Disk stress | 23 | 23 | 25 |
| Packet loss | 18 | 24 | 22 |
| Memory stress | 24 | 24 | 25 |

The forest fixes 12 of the z-score baseline's first-place misses and gives up
four of its first-place hits. It gets one more case right than the top-three
MAD baseline overall. On packet loss that baseline gets two more right than
the forest. The forest's six first-place misses are three delay and three loss
cases. In `re1ss_catalogue_loss_5`, for example, the z-score ranks `catalogue`
first and the forest ranks it second. These are exploratory comparisons on
recorded incidents with supplied fault times. Train Ticket remains reserved.

[First-minute scores](../results/observation/transfer_60s/summary.csv) ·
[Per-incident ranks](../results/observation/transfer_60s/per_case.csv) ·
[Training and test manifest](../results/observation/transfer_60s/manifest.json)

## Reproduce and verify

With the pinned project environment and Online Boutique data already set up:

```powershell
.\.venv\Scripts\python.exe -m rca.download --subset RE1-SS
.\.venv\Scripts\python.exe -m rca.observation windows
.\.venv\Scripts\python.exe -m rca.observation transfer
.\.venv\Scripts\python.exe -m rca.observation transfer --seconds 60
.\.venv\Scripts\python.exe scripts/verify_observation.py
.\.venv\Scripts\python.exe scripts/build_reports.py
```

The verifier independently checks observation boundaries, recomputes the
z-score and MAD rankings from raw telemetry, checks the summaries, and
compares the full-record Online Boutique reference rankings with the original
experiment.
The [Train Ticket reservation](../results/observation/reservation.json) records
125 case IDs from the pinned index. Train Ticket telemetry was left unopened
for a later evaluation with model choices fixed in advance.
