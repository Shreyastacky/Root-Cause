# Observation windows and cross-application transfer

## Datasets

Use the official [RCAEval dataset](https://huggingface.co/datasets/phamquiluan/RCAEval/tree/afeacb11bcc94dadfd1c8f483ee4377b2b8b614e) at revision `afeacb11bcc94dadfd1c8f483ee4377b2b8b614e`.
RE1-OB (Online Boutique) is development data. RE1-SS (Sock Shop) is the first
cross-application test. It belongs to the same metrics-only benchmark suite and
shares the five fault families. Choose it before downloading its telemetry.
Reserve the entire RE1-TT (Train Ticket) subset for later evaluation. Record its
case IDs from the pinned index and leave its telemetry unopened.

## Fixed rankings

1. **Nonconstant z-score.** Reuse the existing maximum standardized mean-shift
   ranker, which omits metrics with zero pre-injection standard deviation.
2. **MAD max.** For each metric, calculate the absolute difference of before and
   after medians divided by `1.4826 × MAD_before`, where MAD is the median absolute
   deviation from the before median. Use at least two finite before values and
   one finite after value. Omit metrics with zero MAD or a nonfinite score. The
   service score is the largest remaining metric score.
3. **MAD top 3 mean.** Use the same metric scores and average the largest three
   per service, or all usable scores if fewer than three remain. This comparison
   changes only aggregation. Record how many metrics and services MAD can score.
4. **Random Forest.** Reuse the 48 numeric features, model parameters and seed
   from [the original protocol](ML_PROTOCOL.md). For transfer, retain the fixed
   feature schema and use its existing zero fill for absent known metrics. If
   additional metric types occur, ignore those types for the forest and report
   them. Keep the candidate services from the full frame, with zero-filled
   feature rows for services that have none of the eight known metric types.
   Halt if an evaluable incident contains none of the known types at all.

Use every observed service prefix and break score ties alphabetically. For the
MAD methods, a service without a score sorts last. If an entire incident has no
usable MAD scores, record a miss and retain it in the comparison denominator.
No model receives case names, service names as features, or target metadata at
inference. The supervised model uses training root labels only. Rankings are
scored against the annotated root after inference.

## Within Online Boutique

Use the same pre-injection history in each condition. For a budget of `H` seconds,
include post-injection rows in `[injection, injection + H)`. Compare 60, 180,
and 300 seconds against the full record. These round budgets were chosen from
the index's recording durations before testing rankings. A recording must
reach the last second of the budget and provide at least two pre-injection
rows and one post-injection row. This checks recording span, not gap-free
coverage. Record the actual row counts. Count unavailable budgets as misses in
the all-cases denominator and report the shared eligible cohort separately.

Reuse the original scenario-grouped CV assignments. At each cutoff refit the
same forest on the corresponding clipped training rows and predict held-out
incidents at that cutoff. Use full-record rows for the full-record forest. Keep
all repeats of each root-service/fault-type pair in one fold. Treat this as
exploratory analysis of previously examined data with known injection times.

## Transfer to Sock Shop

Fit one full-record forest on the evaluable RE1-OB cases before opening any
RE1-SS telemetry for analysis. Score all indexed RE1-SS cases with the four
fixed methods under the full-record setting. Record the pinned data and code
hashes, training IDs, test IDs and feature schema. Make no model or aggregation
choices from the transfer scores. This is transfer to one other application
within RCAEval under the same fault families and known injection times.

The [first-minute follow-up](PROJECT_PLAN.md) repeats transfer with both the
Online Boutique training windows and Sock Shop test windows clipped to 60
seconds. The same methods, features, candidate policy, and denominators apply.
This compares methods at the same cutoff on a previously studied application.

Report AC@1/3/5 and Avg@5 for all supplied cases and the common cohort with
usable recording windows, including MAD abstentions in both denominators.
Save per-case ranks, status, window row counts, and per-fault results. Count an
absent annotated root as a miss and record whether it was present.
