# Final evaluation speaker outline

Use presentation/Final_Evaluation.pptx. Open Run Demo.cmd before the talk, or use the embedded offline replay.

## 1. The research question

- Which service received the fault injection?
- Several services can show symptoms.
- Use the known fault time and first minute of telemetry.

## 2. A misleading symptom

- Product catalog received packet loss in the worked Online Boutique example.
- In the full recording its strongest standardized shift was 14.99.
- Checkout reached 171.58. A large shift can point away from the injected root.

## 3. How the model ranks services

- Split each incident's telemetry at the supplied injection time.
- Calculate six features for each of eight metric types per service.
- Average the 300 trees' scores and sort the candidates.

## 4. How the model was tested

- Group Online Boutique scenarios so repeats stay together.
- Fit the transfer model on 123 usable Online Boutique incidents.
- Use Sock Shop as the earlier comparison and Train Ticket as the reserved 125-case final test.

## 5. Final ranking results

- Forest, top-three MAD and z-score gave 92, 83 and 80 first-place hits.
- Forest and z-score tied at 113 top-three hits.
- The paired scenario interval for forest minus top-three MAD spans zero.

## 6. Differences between faults

- Memory contributed 25/25 hits and CPU 24/25.
- Disk contributed 20/25, network delay 13/25, packet loss 10/25.
- Co-occurring symptoms are a plausible challenge. The recordings alone cannot establish their causal paths.

## 7. Live demonstration

- Start with incident 001. Inspect the CPU contribution and reveal the root.
- Repeat for 008. The forest follows a misleading CPU change and the median rule succeeds.
- Let the audience choose another case from all 125 recordings.

## 8. What the result supports

- A first-minute shortlist of three contained the root in 113/125 Train Ticket cases.
- The experiment assumes the fault start time and one injected service.
- Testing alert timing on new data would address the next operational question.
