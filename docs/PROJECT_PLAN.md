# Project plan for first-minute root-cause localization

This is the pre-final milestone plan. The Train Ticket experiment has since
been completed under the [final protocol](FINAL_PROTOCOL.md). See the
[evaluation walkthrough](TEACHER_WALKTHROUGH.md) for the measured results.

## Research question

Given the recorded fault start time and the next 60 seconds of metrics, can a
Random Forest put the service where the fault was injected higher on the list
than a simple before/after anomaly score?

## Current work and what needs fixing

The project already has four executed notebooks covering the data, z-score
baselines, the Random Forest, and robustness checks. The original forest uses
48 numeric features and splits Online Boutique by whole fault scenarios. The
full-record results also include transfer to Sock Shop. A separate neural
experiment reproduced the forest at 60 seconds on Sock Shop, but the saved
first-minute comparison was between forest and neural methods. The existing
PowerPoint files describe the October Online Boutique milestone.

## Changes for this review

1. Keep the original 48 features and fixed Random Forest. Use the nonconstant
   z-score as the main baseline. Keep the earlier robustness and MAD analyses
   available as supporting experiments.
2. Use all available before-fault history and timestamps in `[start, start + 60)`
   afterward. Reuse the existing Online Boutique 60-second grouped evaluation.
   Train on eligible Online Boutique incidents and compare the same methods on
   the same 125 Sock Shop incidents at 60 seconds. Keep the original full-record
   comparison as a separate reference. Report the first-place and top-three
   hit counts, breakdown by fault type, and cases each method gets wrong. Keep
   unavailable recordings in the all-cases denominator as misses.
3. Trace one real held-out Online Boutique incident from its measured CPU
   readings to a z-score, the six CPU features, and the saved forest ranking.
   Show a case the forest misses as well. The worked example should let a
   student recompute the calculation and check the answer against the files.
4. Give the teacher material one path from the data to the result. Update the
   README, walkthrough, and slide outline. Archive the earlier neural
   experiment outside the active project. Verify the code, saved rankings,
   and links in the walkthrough before handing it over.

## After the review

Train Ticket stays reserved. Before opening its telemetry, record the final
feature schema, model settings, time cutoff, and scoring rules. Run a single
cross-application evaluation under that frozen setup and report the outcomes.
The current project assumes a known fault start time and a single annotated
root service per incident. Alert-driven detection is a separate study.
