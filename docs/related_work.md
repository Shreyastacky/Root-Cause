# Related work for the progress review

These are reading references, not methods reproduced in this project. Reported
numbers from different papers are not directly comparable to our experiment.

| Work | Main idea | Why it matters here | Primary source |
| --- | --- | --- | --- |
| MicroRCA (NOMS 2020) | Uses an attributed graph and correlations between performance symptoms and resource measurements to localize faults. | Establishes a graph-based approach to anomaly propagation. | [Paper](https://doi.org/10.1109/NOMS47738.2020.9110353) |
| RCD (NeurIPS 2022) | Treats failures as interventions and uses localized, hierarchical causal discovery. | Shows why learning an entire causal graph may be unnecessary. | [Author-hosted paper](https://azamikram.github.io/files/rcd.pdf) |
| CIRCA (KDD 2022) | Identifies changes in conditional distributions under a causal model informed by system architecture. | Separates a root cause indicator from changes explained by its parents. | [Paper](https://arxiv.org/abs/2206.05871) |
| BARO (FSE 2024) | Robust RCA using multivariate Bayesian online change-point detection. | Relevant additional baseline; the optional package is separate from our z-score implementation. | [Paper](https://doi.org/10.1145/3660805) |
| Eadro (ICSE 2023) | Jointly learns anomaly detection and root cause localization using metrics, logs, traces, and service dependencies. | Illustrates how a broader task can combine several telemetry sources with anomaly detection. | [Paper](https://arxiv.org/abs/2302.05092) |
| RCAEval (WWW Companion 2025) | Supplies annotated microservice failure datasets and a reproducible RCA evaluation framework. | Source of the data; our current task ranks services rather than individual metrics. | [Paper](https://arxiv.org/abs/2412.17015), [official repository](https://github.com/phamquiluan/RCAEval) |

The BARO entry is based on the title and official RCAEval reference; its full
publisher page was not accessible during setup. We do not claim a full-paper
reproduction of any of these methods.

## Scope of the current project

The current study compares a service-level Random Forest and statistical
baselines using recorded metrics and supplied fault times. It tests held-out
scenarios in Online Boutique and transfer to Sock Shop, including a matched
first-minute comparison. A separate application, Train Ticket, is reserved
for evaluation in the original plan. The completed [final evaluation](TEACHER_WALKTHROUGH.md)
uses its 125 incidents under the fixed settings.
