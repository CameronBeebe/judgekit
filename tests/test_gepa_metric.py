import inspect
import os
import socket

import pytest

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
dspy = pytest.importorskip("dspy", minversion="3.4.1")
from dspy.utils.dummies import DummyLM

from examples.dspy_gepa_optimize import run
from judgekit import Criteria, Judge, JudgeModule
from judgekit.gepa_metric import GEPAMetric, GEPAJudgmentUnavailable


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("offline test cannot use the network")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)


def make_module(score):
    return JudgeModule(Judge(lambda p, c: {"rationale": "fixture", "score": score},
                             Criteria("toy", ["validity"], {}, "checks correctness")),
                       observe_name=None)


def test_stock_constructor_rejects_legacy_metric_and_accepts_explicit_adapter():
    module = make_module(0)
    opts = {"max_metric_calls": 1, "instruction_proposer": lambda **kwargs: {}}
    with pytest.raises(TypeError, match="five arguments"):
        dspy.GEPA(metric=module.as_metric(), **opts)
    metric = GEPAMetric(module)
    inspect.signature(metric).bind(None, None, None, None, None)
    assert dspy.GEPA(metric=metric, **opts).metric_fn is metric
    ex, pred = dspy.Example(), dspy.Prediction(answer="bad")
    assert metric(ex, pred) == 0
    feedback = metric(ex, pred, [], "step", [])
    assert feedback.score == 0
    assert feedback.feedback == "Program-level feedback: fixture"
    assert [r.status for r in metric.events] == ["scored", "scored"]


def test_stock_compile_executes_program_and_predictor_callbacks():
    rows = run()
    assert {r.phase for r in rows} == {"program_score", "predictor_feedback"}
    assert all(r.status == "scored" for r in rows)


def test_stock_compile_does_not_expose_a_candidate_after_invalid_judgment():
    metric = GEPAMetric(make_module(True))
    optimizer = dspy.GEPA(metric=metric, max_metric_calls=1, num_threads=1,
                          instruction_proposer=lambda **kwargs: {}, use_merge=False)
    train = [dspy.Example(question="train").with_inputs("question")]
    validation = [dspy.Example(question="validation").with_inputs("question")]
    with dspy.context(lm=DummyLM([{"answer": "4"}] * 8)):
        student = dspy.Predict("question -> answer")
        with pytest.raises(GEPAJudgmentUnavailable, match="no program is returned"):
            metric.compile(optimizer, student, trainset=train, valset=validation)
    assert any(e.status == "abstained" and e.score is None for e in metric.events)
