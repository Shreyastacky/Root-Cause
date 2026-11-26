# Final evaluation speaker outline

Use presentation/Final_Evaluation.pptx (13 slides, speaker notes on every slide).
Open Run Demo.cmd before the talk, or use the offline replay. Earlier milestone
decks are in presentation/milestones/.

## 1. The problem (slides 1–2)

- When one service gets a fault, its callers slow down too.
- Real example: checkout scored 171.58, the injected product catalog only 14.99.
- Question: given the fault start time, which service should an engineer inspect first?

## 2. Task and data (slides 3–4)

- Input: per-service metrics plus the known fault time. Output: every service ranked.
- AC@k: is the true root in the top k? AC@1 is the main score.
- RCAEval RE1: Online Boutique, Sock Shop, Train Ticket, 125 incidents each, five fault types.

## 3. Method (slides 5–6)

- Split at the fault time: all history before, first 60 seconds after.
- Six features for each of eight metric types, 48 per service. Names never reach the model.
- Worked example: a CPU shift of 436.44 standard deviations becomes a signed log shift of 6.08.

## 4. Training and evaluation design (slides 7–8)

- 123 roots among 1,649 service rows, so balanced class weights and ranking metrics.
- Five grouped folds keep the repeats of each service and fault pair together.
- Train Ticket protocol written before its download; scored once.

## 5. Shortcut check (slide 9)

- Availability flags alone reach 27.6% AC@1; behaviour features alone reach 92.7%.
- Holding out each root service in turn still gives 93.5%.
- The most used features are CPU, memory and tail-latency changes.

## 6. Final test (slides 10–11)

- Train Ticket: forest 92/125 first, top-three MAD 83, z-score 80.
- Forest and z-score tie at 113 in the top three. The paired interval spans zero.
- 27 of 33 forest misses were network delay or packet loss.

## 7. Explanations and live demo (slide 12)

- Incident 001: CPU splits add 0.264; the forest is right and MAD puts the root fifth.
- Incident 008: food-service CPU misleads the forest; MAD finds auth-service.
- Run Demo.cmd and let the examiner choose another incident.

## 8. Conclusion and limitations (slide 13)

- 113/125 Train Ticket roots were in the forest's first three suggestions.
- Known start time, one root per incident, one benchmark, 25 scenarios.
- Next: start from alert time and add the service call graph for network faults.
