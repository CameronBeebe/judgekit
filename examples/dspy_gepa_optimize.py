"""Offline stock DSPy GEPA example, not a live benchmark.

Run: python -m examples.dspy_gepa_optimize
Install the pinned dependencies with python -m pip install -e '.[gepa]'.
"""
import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def run():
    import dspy
    from dspy.utils.dummies import DummyLM

    from judgekit import Criteria, Judge, JudgeModule
    from judgekit.gepa_metric import GEPAMetric

    criteria = Criteria("arithmetic", ["exact answer"], {}, "Return a usable exact-match judgment.")

    def oracle(prompt, config):
        if prompt.candidate_text == "4":
            return {"score": 1.0, "rationale": "The answer matches."}
        return {"score": 0.0, "rationale": "Add the two printed numbers."}

    judge = Judge(oracle, criteria)
    metric = GEPAMetric(JudgeModule(judge, observe_name=None))
    train = [dspy.Example(question="What is 2 + 2?").with_inputs("question")]
    validation = [dspy.Example(question="What is 3 + 1?").with_inputs("question")]
    student = dspy.Predict("question -> answer")
    # Constant dummy actor and a deterministic proposer test wiring, not learning.
    dummy = DummyLM([{"answer": "4"}] * 40)
    with dspy.context(lm=dummy):
        optimizer = dspy.GEPA(metric=metric, max_metric_calls=4, num_threads=1,
                              instruction_proposer=lambda **kwargs: {},
                              skip_perfect_score=False, use_merge=False)
        metric.compile(optimizer, student, trainset=train, valset=validation)
    return metric.events


if __name__ == "__main__":
    print(f"Recorded {len(run())} offline GEPA callbacks.")
