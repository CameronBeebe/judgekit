"""Partial identification of paired score differences with ungraded cases."""
import json
from fractions import Fraction


def paired_bounds(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("use identical nonempty frozen task IDs on both sides")
    def limits(score):
        if score is None:
            return Fraction(0), Fraction(1)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
            raise ValueError("scores must be None (ungraded) or finite numbers in [0,1]")
        return (Fraction(str(score)),) * 2

    endpoints = [(limits(a), limits(right[key])) for key, a in left.items()]
    n = len(endpoints)
    low = sum(a[0] - b[1] for a, b in endpoints) / n
    high = sum(a[1] - b[0] for a, b in endpoints) / n
    return {"paired_mean_a_minus_b": [float(low), float(high)],
            "scored_counts": [sum(x is not None for x in v.values()) for v in (left, right)],
            "paired_tasks": n,
            "identified_winner": "a" if low > 0 else "b" if high < 0 else None}


if __name__ == "__main__":
    print(json.dumps(paired_bounds({"task-1": .90, "task-2": None},
                                   {"task-1": .65, "task-2": .65}), indent=2))
