"""Deterministic fault injection against JudgeKit, with a legacy decoder comparator.

Run from repository root: python -m experiments.verdict_replay
No hosted judge, provider SDK, randomness, or observations of real model quality.
"""
import json

from judgekit import Criteria, Judge

# Inputs mirror the former parser's score field; labels are controlled, not curated.
CASES = (
    ("good", True, .85),
    ("bad", False, .1),
    ("numerical_nan", False, float("nan")),
    ("overflow", False, float("inf")),
    ("boolean", False, True),
    ("out_of_range", False, 1.2),
)


def replay():
    criteria = Criteria("exact-answer", ["correctness"], {}, "Judge the answer by its exact match.")
    rows = []
    for case, gold, value in CASES:
        # Legacy behavior for these numeric inputs, including bool and not-a-number.
        old = max(0.0, min(1.0, float(value)))
        judge = Judge(lambda p, c: {"score": value, "rationale": "controlled"}, criteria)
        result = judge.evaluate(case, "offline")
        rows.append({"case": case, "gold": gold, "legacy_score": old,
                     "legacy_pass": old >= .6, "current_pass": result.passed,
                     "current_status": result.details["evaluation_status"]})
    return {"cases": rows, "metrics": {
        "n": len(rows),
        "legacy_false_passes": sum(row["legacy_pass"] and not row["gold"] for row in rows),
        "current_false_passes": sum(row["current_pass"] and not row["gold"] for row in rows),
        "current_abstentions": sum(row["current_status"] == "abstained" for row in rows),
    }}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
