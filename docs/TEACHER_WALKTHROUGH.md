# Root Cause Localization in Microservices

## Final evaluation rehearsal

Open **presentation/Final_Evaluation.pptx** and **Run Demo.cmd**. For a laptop
without Python, open **presentation/Offline_Demo.html**. The offline file
replays verified results. The launcher opens the website at `http://127.0.0.1:8765/`.
Start **Live shop lab → CPU stress · Catalog → Run fault drill** to show how the
model ranks a real running application. Allow about 75 seconds for the baseline and
first-minute observations. Select **Benchmark recordings** for cases 001 and 008.

**Opening, 30 seconds.** “If one microservice slows down, several others may
show symptoms. We ask which service an engineer should inspect first. Given a
known start time, we compare each candidate's normal history with its first
minute after injection. Our model learned on one application, then faced 64
candidates per incident on a completely held-out application.”

**Method, 60 seconds.** Use slides 5–7. Each metric supplies six numbers. With
eight metric types that gives 48 features per service. During training only
the injected service gets label 1. The forest combines threshold decisions
across features and ranks each incident's candidate services. Service names
are used to display the answer. They never enter the forest. Compare with the
mean of the largest three median-based anomaly scores per service.

**Evidence, 45 seconds.** Use slides 10–11. On Train Ticket the forest ranked
92/125 roots first. MAD ranked 83 first. The forest and z-score each reached
113/125 at top three. Repeats of the same injected service and fault are related.
Our scenario-level interval for the forest-minus-MAD advantage spans zero.
Say “nine additional first-place hits in this test.”

**Live demo, 90 seconds.**

1. Open incident **001**. The model puts `ts-auth-service` first at 0.922.
   Select CPU. Its mean rises from 29.62 to 48.32. CPU-related decisions add
   0.264 to the model's score. Ask the audience which service to inspect, then
   reveal the injection. MAD put the correct service fifth.
2. Switch to **008**. The forest puts `ts-food-service` first at 0.675.
   CPU rose at that service as well. Reveal the actual delay injection into
   `ts-auth-service`. It ranked fifth, while MAD placed it first. The plot
   illustrates a symptom that misled the model. Its cause remains unresolved.
3. Invite the examiner to choose any recording. The model and cutoff stay fixed.
   End on the practical result: inspecting three candidates covered 113 incidents.

### Likely follow-up questions

- **Where is the ML?** The training labels teach each tree thresholds that
  distinguish roots from other candidates. The model averages the 300 tree
  scores. MAD and z-score have no training step.
- **Why avoid ordinary classification accuracy?** With 64 candidates and one
  root, predicting “non-root” for everyone gets 63/64 candidate labels right.
  It finds zero faulty services.
- **Why did performance drop on Train Ticket?** The application changed and the
  candidate list grew from 15–16 on Sock Shop to 64. The experiment changes
  both at once, so we cannot assign the drop to either factor alone.
- **How do the explanations work?** In each tree, follow the candidate's path.
  At each split, record the change in positive-class fraction. Add the changes
  by metric, then average across trees. Starting score plus all contributions
  equals the candidate's score. The calculation explains model behavior.
- **Is 73.6% better than 95.2%?** These are different applications under the
  same 60-second budget. Sock Shop was already explored. Train Ticket was the
  reserved final test and gives the headline figure for the final evaluation.
- **Can we use it during an outage?** The study assumes a known injection time,
  usable pre-fault history and a single root. Alert timing, multiple faults and
  production performance still need testing.

## Earlier Sock Shop milestone

> When a microservice fails, several services may show abnormal CPU, latency,
> or errors. My project ranks the services an engineer should investigate.
> I start with the benchmark's known fault time and compare each service's
> normal history with its first minute after the fault.
>
> My baseline ranks a service by its largest standardized metric change.
> My Random Forest learns from labeled incidents and combines 48 measurements
> of change per service. On Sock Shop, the forest trained on Online Boutique
> put the correct service first in 119 of 125 incidents. The z-score baseline
> got 111 and the median-based baseline got 118. Packet loss and network delay
> account for all six first-place misses by the forest.

## Follow one incident through the pipeline

Use `re1ob_adservice_cpu_3`. The annotation says `adservice` received CPU stress.
The recording contains 2,100 before-fault rows and 60 rows in the first minute.
The raw table has one row per timestamp. Feature extraction turns it into one
row per candidate service for the model.

1. **Measure the change.** `adservice` CPU has a before-fault mean of **1.6245**,
   a before-fault standard deviation of about **0.1065**, and a first-minute
   mean of **48.1206** in recorded units. The absolute mean change is about
   46.50. Dividing by the unrounded standard deviation gives **436.44**. The
   z-score baseline calculates this for every usable metric, then takes the
   largest score per service. It skips metrics with zero before-fault
   variation because dividing by a tiny number can exaggerate a small change.
2. **Build one service feature row.** For CPU the forest receives the six values
   below. It gets the same six kinds of information for each of eight metric
   types, for **48 features** per service. An unavailable metric has an all-zero
   feature block with its availability flag set to zero.
3. **Score and rank.** Each tree follows threshold rules on numeric features.
   The forest averages the trees' root-class scores and sorts candidates from
   highest score to lowest. Both methods put `adservice` first in this example.
   The forest ranks `main` second and `paymentservice` third.

| CPU feature | Value | How to explain it |
| --- | ---: | --- |
| Availability | 1 | There were enough readings on both sides. |
| Signed log shift | 6.0809 | `ln(1 + 436.44)`. It compresses large changes and keeps their direction. |
| Relative mean shift | 0.9347 | Divide the mean difference by the sum of the absolute means. |
| Log variability ratio | 5.8105 | The log of after-fault standard deviation divided by before-fault standard deviation. |
| Constant before fault | 0 | The before-fault CPU readings varied. |
| Zero to nonzero | 0 | The before-fault CPU readings already contained nonzero values. |

The formulas use a small `1e-8` term to keep denominators and logarithms
defined. See the [fixed feature definitions](ML_PROTOCOL.md).

Run these from the project directory with its Python environment active.

```powershell
python scripts/show_case.py re1ob_adservice_cpu_3
python scripts/show_case.py re1ob_productcatalogservice_loss_3 --metric latency-50
```

In the second case, the benchmark injected packet loss into
`productcatalogservice`. Both methods rank `checkoutservice` first and the
annotated root fourth. The readings show why a list of suspects can be more
useful than a single alarm. The benchmark annotation supplies the actual root.

## How the evaluation works

- **Training labels.** For each training incident, the annotated root service
  gets label 1. Every other candidate gets 0. The model sees numeric telemetry
  features. Service names, fault labels, and case IDs stay in the metadata.
- **Online Boutique test.** Keep all repeats of a root-service and fault-type
  combination together in one of five folds. Train on four folds and score the
  remaining fold. This gives each usable incident one held-out prediction.
- **Sock Shop test.** Train on 123 usable Online Boutique incidents, then score
  all 125 Sock Shop incidents. Both apps use the same benchmark fault families.
- **What gets counted.** AC@1 counts incidents where the correct service is
  first. AC@3 counts incidents where it is among the first three. Two Online
  Boutique recordings lack usable windows. Counting them as misses changes
  the forest's AC@1 from 113/123 to 113/125.

| First-minute method | Online Boutique AC@1 | Online Boutique AC@3 | Sock Shop AC@1 | Sock Shop AC@3 |
| --- | ---: | ---: | ---: | ---: |
| Nonconstant z-score | 102/123 (82.93%) | 117/123 (95.12%) | 111/125 (88.80%) | 123/125 (98.40%) |
| Random Forest | 113/123 (91.87%) | 120/123 (97.56%) | 119/125 (95.20%) | 125/125 (100.00%) |

On Sock Shop, the forest got 12 cases right that z-score missed and missed
four that z-score got right. The supporting median/MAD baseline got 118/125
first, one case behind the forest. It compares the change in the median
(the middle reading) with typical variation before the fault. MAD stands for
median absolute deviation, the middle distance from the before-fault median.
The service score averages its three largest usable metric scores. See the
[complete comparison and fault breakdown](OBSERVATION_RESULTS.md).

## Questions to practice

- **Why Random Forest?** It can combine thresholds across different metrics.
  A single anomaly rule only uses the strongest metric. In training, class
  weights give the rare root examples more influence.
- **Why split by scenario?** Several recordings repeat the same service and
  fault combination. Keeping repeats together makes the test ask how the
  forest handles combinations held out of that fold.
- **What does a high forest score mean?** It moves that service higher on the
  investigation list. Estimating a reliable probability would require a
  separate calibration study.
- **What was tested next?** The final evaluation above used the reserved Train
  Ticket recordings. Alert-driven fault detection remains an open question.

[Project plan](PROJECT_PLAN.md) · [Speaker outline](slide_outline.md) ·
[Executed Random Forest notebook](../notebooks/03_supervised.ipynb)
