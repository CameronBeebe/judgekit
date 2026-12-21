"""DSPy GEPA program-level feedback with an explicit ungraded-result gate."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from threading import Lock


@dataclass(frozen=True)
class MetricEvent:
    phase: str
    predictor: str | None
    status: str
    score: float | None


class GEPAJudgmentUnavailable(RuntimeError):
    """No defensible score was available; discard this optimization result."""


class GEPAMetric:
    """Adapt JudgeModule to DSPy 3.4.1. Use compile() to gate its output."""

    def __init__(self, judge_module):
        self._module = judge_module
        self._events: list[MetricEvent] = []
        self._lock = Lock()
        self._started = False

    @property
    def events(self) -> tuple[MetricEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def _record(self, phase, predictor, status, score=None):
        with self._lock:
            self._events.append(MetricEvent(phase, predictor, status, score))

    def __call__(self, gold, pred, trace=None, pred_name=None, pred_trace=None, program_trace=None):
        phase = "program_score" if pred_name is None else "predictor_feedback"
        try:
            verdict = self._module(example=gold, candidate=self._module._stringify_prediction(pred))
            result = verdict.judge_result
            if result.details.get("evaluation_status") != "scored":
                raise GEPAJudgmentUnavailable("JudgeKit did not produce an admissible score.")
            if isinstance(result.score, bool) or not isfinite(result.score) or not 0 <= result.score <= 1:
                raise GEPAJudgmentUnavailable("JudgeKit did not produce an admissible score.")
        except GEPAJudgmentUnavailable:
            self._record(phase, pred_name, "abstained")
            raise
        except Exception:
            self._record(phase, pred_name, "judge_error")
            raise
        self._record(phase, pred_name, "scored", result.score)
        if pred_name is None:
            return result.score
        import dspy

        # The judge measured the final answer, not the causal contribution of
        # this predictor. GEPA explicitly accepts program feedback at this stage.
        return dspy.Prediction(score=result.score, feedback=f"Program-level feedback: {result.rationale}")

    def compile(self, optimizer, student, *, trainset, valset):
        """One run only. Never return an optimized program after a missing grade.

        DSPy's scorer can catch exceptions and insert a scalar failure_score.
        The caller must not bypass this gate via optimizer.compile directly.
        """
        if optimizer.metric_fn is not self:
            raise ValueError("the optimizer must be configured with this metric")
        with self._lock:
            if self._started:
                raise RuntimeError("create a fresh GEPA metric for each compile")
            self._started = True
            first_event = len(self._events)
        if not trainset or not valset:
            raise ValueError("supply nonempty separate trainset and valset")
        try:
            program = optimizer.compile(student, trainset=trainset, valset=valset)
        except Exception as exc:
            self._assert_complete(first_event, cause=exc)
            raise
        self._assert_complete(first_event)
        return program

    def _assert_complete(self, first_event, cause=None):
        observed = self.events[first_event:]
        failures = sum(event.status != "scored" for event in observed)
        if failures:
            raise GEPAJudgmentUnavailable(
                f"Discard this optimization: {failures} ungraded judge callback(s). "
                "The framework may substitute failure scores; no program is returned."
            ) from cause
        if not observed and cause is None:
            raise GEPAJudgmentUnavailable("Discard this optimization: no judge callbacks were recorded.")
