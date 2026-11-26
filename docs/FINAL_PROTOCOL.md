# Final Train Ticket evaluation

Recorded before downloading Train Ticket telemetry for the final run.

Use the 125 RE1-TT identifiers already listed in the reservation and the
same pinned RCAEval revision as the two earlier studies. Fit the existing
Random Forest on eligible Online Boutique recordings only. Sock Shop was
already inspected and serves as a prior transfer comparison. No refitting,
hyperparameter choice or feature selection uses Train Ticket.

Use all available measurements before the supplied injection and the first
60 seconds starting at injection, with the existing observation-window
eligibility rule. Use the 48 features in rca.features.FEATURE_COLUMNS and
the parameters in rca.supervised.RF_PARAMETERS (300 trees, depth 6, minimum
leaf 3, square-root features, balanced subsamples and seed 42). Preserve
the original preprocessing and alphabetical tie rule. Keep every observed
candidate. The three fixed statistical comparators are nonconstant z-score,
median/MAD maximum and median/MAD top-three mean. Baselines can use all
observed metric types under their existing rules.

Primary endpoint is first-place hits divided by **all 125 reserved incidents**.
An invalid window or absent annotated root counts as a miss. Also report
top-three, top-five, breakdown by injected fault, and paired forest versus
top-three MAD wins and losses. Inspect examples only after scoring. Report
the actual outcome regardless of the direction of the difference.
