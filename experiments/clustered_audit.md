# When 80 accepted answers are only eight independent trials

Evaluate a frozen judge or harness gate on held-out tasks. Rephrases,
retries, and perturbations from a single task are labelled with the same
group. Count separately (1) coverage, the fraction of tasks with any
acceptance, and (2) task-level false-acceptance risk, the chance of any
wrong acceptance **among accepted tasks**. The second metric does not
estimate row-level classification error, and neither metric measures
wrong rejections.

```sh
python -m experiments.clustered_audit
python -m judgekit.audit held_out_decisions.jsonl --target-risk .05 --confidence .95
```

One JSON line per decision: `{"group":"task-04","action":"accept","correct":true}`.
`action` is accept, reject, or abstain. A missing correctness label on an
accepted row suppresses the upper bound rather than counting as correct.

The exact binomial upper limit numerically solves
`Pr[Binomial(n, upper) <= errors] = 1 - confidence`. With zero errors it is
`1 - (1 - confidence)^(1/n)`. Eight tasks with ten perfect duplicates each
give 80 apparently correct rows but only eight clean task trials. The 95%
upper limit is **31.23%**, not the **3.68%** you'd get from 80 independent
tasks. At least 59 independent accepted tasks with zero errors are needed
to put this upper limit below 5%.

Use this bound at one prespecified look, not to monitor labels until you
get a passing result. See the [exact sequential audit comparison](sequential_audit.md)
for the size of that error and alternatives.

## When this conclusion applies

The task groups must be independent and identically distributed from the
intended test population and evaluated under a fixed decision protocol.
Group IDs, judge/configuration, decision threshold, failure definition, and
any retry rules must be frozen before examining test labels. If you choose
the best threshold or route using these observations, use a fresh held-out
set for this calculation or prespecify a simultaneous procedure. Splitting
copies by ID does not make them independent. The resulting limit addresses
test-population error, not distribution shift or shared errors in the labels.

This is related to [Judge, Retrieve, or Abstain](https://arxiv.org/abs/2608.17994),
which evaluates calibrated, selective judging with a retrieval option. Here
we audit fixed accept/reject/abstain decisions and deliberately change the
statistical unit to *tasks*; this neither implements that paper's routing
procedure nor verifies its empirical claim.


## Fixed tasks, incomplete labels

Use `--partial-labels` **only** when the cohort, complete action log, policy,
target and confidence are fixed in advance. It adds a report without
changing the ordinary result. A task is unresolved when it has a missing
accepted label and no known incorrect acceptance. For F known bad tasks
and U unresolved tasks, every completed error count lies between F and
F+U. The upper bound increases with this count; counting all U as bad
therefore gives a conservative upper limit without guessing missing labels.

You can reveal labels in any order and stop on this conservative pass:
passing at any stage implies the *same* completed-data audit passes.
That is not adding tasks until green, dropping pending actions, or
choosing the judge on the evaluation cohort. Labels must be valid; preserve
the same task-level sampling assumptions and acceptance-coverage report.

At 120 accepted tasks, the 5% target at 95% confidence permits one bad
task. With 119 clean and one unresolved, the worst-case bound is 3.8921%.
If four tasks are unresolved with 1, 1, 2, and 10 missing labels, the best
case is clearing the three cheapest tasks using four favorable labels and
skipping the remaining ten. The reported count assumes equal per-label
cost and is a minimum *possible* cost, not a budget guarantee. Two known
bad tasks make certification impossible for this batch even if all the
missing labels are favorable. That is not proof the true risk exceeds 5%.
