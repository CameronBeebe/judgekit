# The same frozen judge, four release rules

Suppose a judge accepts some tasks. Freeze the judge, threshold, task-group
definition, and labeling protocol. Each accepted group is an IID draw with
a fully observed indicator of whether it contains any incorrect acceptance.
The goal is to certify that this conditional risk is below 5%.

**Prediction:** A judge actually has 6% risk. You compute the ordinary
one-sided 95% upper limit after each group, and release at the first green
result, if any, up through 500 groups. Is the chance of release still below
5%?

| Protocol | Pass by 500 at 6% | At 5% | At 2.5% | Pass by 200 at 2.5% |
|---|---:|---:|---:|---:|
| One prespecified look at 500 | 0.311% | 3.429% | 87.212% | 0% |
| Uncorrected look after each group | 6.743% | 18.341% | 94.387% | 62.569% |
| Four prespecified corrected looks | 0.462% | 2.526% | 75.769% | 28.064% |
| Anytime likelihood-ratio mixture | 1.208% | 4.195% | 70.740% | 36.033% |

The ordinary interval is not broken. The decision rule changed: early
favorable runs can release even if the final fixed look would fail. At
6% true risk the uncorrected rule exceeds 5% false certification despite
complete labels, a fixed candidate, and genuinely independent groups.
The 5% column tests the boundary of the null; the 2.5% columns show the
tradeoff between early certification and eventual power.

Run `python -m experiments.sequential_audit` from the checkout.
The code retains integer probability mass for paths that have not yet
crossed; on each new label it moves the passing cells to absorbing
mass. There is no model, simulation seed, or Monte Carlo uncertainty.

## What makes the other rules valid?

- **One look:** Lock the accepted-group count and analyze once. Don't
  use interim results to choose when to report the ordinary bound or
  which policy you evaluate. This is the intended use of `judgekit.audit`.
- **Planned looks:** Before viewing labels, spend .0125 of the error
  budget at each of 100, 200, 350 and 500 accepted groups. This uses
  a 98.75% one-sided bound at each look. The respective allowed error
  counts are 0, 3, 8, and 14. The probability of any false pass is
  at most the sum, .05; the looks need not be independent.
- **Anytime:** At fixed target .05, average two running likelihood
  ratios for alternatives .01 and .025. Each ratio multiplies by
  `q/.05` after an error and `(1-q)/.95` otherwise. Its conditional
  expected multiplier is at most one under the IID null, since it is
  one at risk .05 and decreases as risk increases. The average starts
  at one and is a nonnegative supermartingale, so Ville's inequality
  bounds the probability it ever reaches 20 by .05. This is a fixed-target
  test, not a time-uniform interval, and is only demonstrated here,
  not a mode of the audit CLI. See [Howard et al.](https://doi.org/10.1214/20-AOS1991)
  for time-uniform inference.

These are operating characteristics of one synthetic fixture, not an
estimate of JudgeKit accuracy. None of the protocols as shown permits
switching candidates, selecting favorable labeling order, ignoring
unknown acceptances, or counting correlated variants as independent
tasks. Use genuinely held-out groups after optimization and report
acceptance coverage separately. If selecting among several candidates,
either use a separate final holdout or explicitly account for that
selection as well.
