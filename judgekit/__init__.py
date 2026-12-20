from .api import Criteria, JudgePrompt, JudgeResult, BatchConfig, Judge
from .heuristics import HeuristicJudge
from .registry import CriteriaRegistry, default_registry
from .builders import create_judge, generate_criteria_from_phrase, refine_criteria
from .utils import make_default_judge

__version__ = "0.1.0"

__all__ = [
    "Criteria",
    "JudgePrompt",
    "JudgeResult",
    "BatchConfig",
    "Judge",
    "HeuristicJudge",
    "CriteriaRegistry",
    "default_registry",
    "create_judge",
    "generate_criteria_from_phrase",
    "refine_criteria",
    "make_dspy_metric",
    "JudgeModule",
    "attach_metric_to_program",
    "make_default_judge",
    "__version__",
]



def __getattr__(name):
    # Keep historical exports without requiring DSPy for a local judge or replay.
    if name == "JudgeModule":
        from .dspy_module import JudgeModule
        return JudgeModule
    if name in {"make_dspy_metric", "attach_metric_to_program"}:
        from . import dspy_integration
        return getattr(dspy_integration, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
