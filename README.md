# judgekit

Status: experimental LLM judge and offline evaluation toolkit.

judgekit scores text against a rubric with an LLM judge. It ships five preset rubrics, can generate or refine a rubric from a short phrase, wraps a judge as a DSPy metric, and includes a mock judge for offline tests. The legacy DSPy metric is two-argument; use the dedicated adapter below for GEPA. The bundled provider adapter defaults to xAI, and the heuristic is an essay-style diagnostic.

## Start offline

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m experiments.verdict_replay
```

The core requires no hosted provider, DSPy, or tracing. Install `.[provider]`
for the OpenAI-compatible provider adapter, `.[dspy]` for DSPy integration,
and `.[tracing]` for Laminar. To inject a local judge, pass your callable to
`create_judge("BalancedEssay", llm_callable=...)`.

Read `result.details["evaluation_status"]` before using its numeric score.
`scored` includes a legitimate zero. `abstained` means the provider response
could not be graded; its numeric zero is a compatibility sentinel, not a
quality measurement. A heuristic, when configured, is kept as a diagnostic
and cannot pass the model verdict. Transport exceptions still propagate.
The legacy DSPy float metric lacks an abstention channel: do not use its
score-only path for calibration without first filtering structured verdicts.

The replay is fault injection, not a model benchmark. Four malformed scores
used to become perfect passes; the corrected parser abstains on those four
while preserving both valid cases. It makes no claim about how often a model
produces malformed responses or how often a valid score agrees with a human.

## DSPy GEPA (pinned, offline example)

```sh
python -m pip install -e '.[gepa,test]'
python -m examples.dspy_gepa_optimize
python -m experiments.missing_score_bounds
```

`GEPAMetric` accepts the stock DSPy 3.4.1 callback signature. Pass it to
`dspy.GEPA(metric=metric, ...)` and call
`metric.compile(optimizer, student, trainset=..., valset=...)`, not
`optimizer.compile` directly. Program-level scores stay distinct from
program-level critiques passed during predictor feedback. The example uses
a dummy actor and oracle judge. It exercises both phases; it does not
demonstrate model improvement.

GEPA's internal evaluation can catch judge failures and substitute a
numeric failure score. The guarded call records structured metric events
and discards the output program if any judge callback is ungraded, even
if the framework produced a candidate. It does not claim that GEPA stops
before spending its configured budget. A valid zero remains valid. Use
disjoint task families for training, validation and final test, and do
not use GEPA's scalar search score as a holdout result.

With equally weighted frozen task IDs, report scoring coverage and bounded
paired differences if responses are missing. A scores .90 and abstains;
B scores .65 twice. Zero filling ranks B while scoring only available cases
ranks A. Without assumptions beyond scores in [0,1], A minus B lies in
[−.20,+.30]; this fixture does not identify a winner.

## Related tools and research

- [DSPy](https://dspy.ai) supports LLM judges as metrics directly, and [GEPA](https://dspy.ai/current/api/optimizers/GEPA/overview/) takes a score plus text feedback.
- Judge alignment against human labels: [MLflow's GEPA judge aligner](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/gepa/), [LangSmith](https://docs.langchain.com/langsmith/improve-judge-evaluator-feedback), [Ragas](https://docs.ragas.io/en/stable/howtos/applications/align-llm-as-judge/).
- Papers:
  - [Who Validates the Validators? (EvalGen)](https://arxiv.org/abs/2404.12272)
  - [Debate Training Reduces Reward Hacking in RLAIF](https://arxiv.org/abs/2608.17776)
  - [LLM-as-a-Judge Is Not an Oracle (PROCTOR)](https://arxiv.org/abs/2609.02246)

My ongoing DSPy work on dialectical and critic-based evaluation is in [diaspy](https://github.com/CameronBeebe/diaspy).
