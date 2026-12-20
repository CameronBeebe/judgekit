# Two passes are not a trajectory

Under a 0.70 threshold, candidate A gets 0.80 under the original rubric.
The loop revises the rubric; then candidate B gets 0.90. **Predict: did B
improve, and could you still accept it under the original rubric?**

| Offline replay | A, original | A, revised | B, original | B, revised |
|---|---:|---:|---:|---:|
| Regression by both rubrics | **0.80** | 0.95 | 0.60 | **0.90** |
| No candidate clears both | **0.80** | 0.10 | 0.20 | **0.90** |
| Improvement by both rubrics | **0.80** | 0.70 | 0.95 | **0.90** |

The real loop observes exactly the two bold cells in all three fixtures.
It reaches the same two-pass budget in each. The fixture injects grades
through the CLI; it is not evidence that any hosted judge has regressed.

## Buy the evidence for the claim you actually need

- **Did B preserve original acceptance?** Grade B once against the original
  frozen rubric and judge settings, with the original threshold. No need
  to grade A against the revised rubric for this claim.
- **Did B improve under both rubrics?** Also grade A against the frozen
  revised rubric. Compare within each rubric, not across score scales.
  Report unknown if a required grade is missing or abstained.
- **Does B generalize?** Neither bridge check answers this. Freeze the
  chosen candidate and verify separately on held-out tasks. Document an
  intentional goal change as a change, rather than treating the old
  rubric as binding if that requirement was explicitly retired.

If both scales really are comparable, the equally weighted mean of the
two within-rubric score changes is one possible descriptive contrast:
`[(B_orig - A_orig) + (B_revised - A_revised)] / 2`. Given only the
observed 0.80 and 0.90, and scores in [0,1], its sharp range is
[-0.45, +0.55]; either endpoint is attainable by assigning the crossed
cells to opposite endpoints of [0,1]. This decomposition is optional and
does not identify a causal effect or justify comparing incompatible scales.

[EvalGen](https://arxiv.org/abs/2404.12272) studies criteria changes as
people see model outputs. Adaptive refinement is useful; the point here
is to avoid mistaking finishing the search for validating its result.

Reproduce with `python -m pytest -q tests/test_loop.py -k budget`. The
default loop still performs exactly its existing grades and refinements;
it does not incur bridge calls.
