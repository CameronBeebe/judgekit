"""Audit false acceptance at one prespecified look on held-out task groups."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k); compute with scaled log terms to avoid underflow."""
    if p == 0:
        return 1.0
    if p == 1:
        return float(k == n)
    log_no = math.log1p(-p)
    log_odds = math.log(p) - log_no
    terms = [n * log_no]
    for i in range(k):
        terms.append(terms[-1] + math.log(n - i) - math.log(i + 1) + log_odds)
    peak = max(terms)
    return math.exp(peak) * math.fsum(math.exp(x - peak) for x in terms)


def upper_binomial_bound(errors: int, accepted: int, confidence: float = .95):
    """One-sided Clopper-Pearson upper bound; None without accepted cases."""
    if type(errors) is not int or type(accepted) is not int or not 0 <= errors <= accepted:
        raise ValueError("expected integer counts 0 <= errors <= accepted")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    if not accepted:
        return None
    if errors == accepted:
        return 1.0
    tail = 1 - confidence
    if errors == 0:
        return -math.expm1(math.log(tail) / accepted)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _binomial_cdf(errors, accepted, mid) > tail:
            lo = mid
        else:
            hi = mid
    return hi


def _partial_label_report(active, known_errors, best, *, target, confidence):
    n = len(active)
    missing = sorted(labels.count(None) for labels in active
                     if False not in labels and None in labels)
    worst_count = known_errors + len(missing)
    worst = upper_binomial_bound(worst_count, n, confidence) if missing else best
    min_labels = None
    if not n:
        status = "no_accepted_tasks"
    elif worst <= target:
        status = "passes_worst_case"
        min_labels = 0
    elif best > target:
        status = "no_completion_can_certify"
    else:
        status = "labels_can_change_result"
        # Find how many whole unresolved tasks must clear, with all new
        # labels favorable. The cheapest tasks minimize the cost in rows.
        lo, hi = known_errors, worst_count
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if upper_binomial_bound(mid, n, confidence) <= target:
                lo = mid
            else:
                hi = mid
        min_labels = sum(missing[:worst_count - lo])
    return {
        "scope": "fixed_cohort_complete_action_log",
        "accepted_tasks": n,
        "known_bad_tasks": known_errors,
        "unresolved_tasks": len(missing),
        "worst_case_bad_tasks": worst_count,
        "worst_case_upper_bound": worst,
        "status": status,
        "best_case_additional_labels_to_certify": min_labels,
    }


def audit(rows, *, target_risk=.05, confidence=.95, partial_labels=False):
    """Each group is a task; label is whether accepting this case was correct.

    Group error is at least one incorrect acceptance, conditional on the
    group having any acceptance. Rows are descriptive; only the group unit
    is eligible for a risk bound. Enable partial_labels only for a frozen
    cohort with complete action records; see experiments/clustered_audit.md.
    """
    if not 0 < target_risk < 1:
        raise ValueError("target_risk must be strictly between zero and one")
    groups = {}
    total = row_accepts = row_errors = row_unlabeled = 0
    for row in rows:
        try:
            group, action = row["group"], row["action"]
        except (KeyError, TypeError) as exc:
            raise ValueError("each row needs group and action") from exc
        label = row.get("correct")
        if not isinstance(group, str) or not group.strip() or action not in ("accept", "reject", "abstain"):
            raise ValueError("expected a nonempty group and accept/reject/abstain action")
        if label is not None and type(label) is not bool:
            raise ValueError("correct must be true, false, or null")
        total += 1
        accepted = groups.setdefault(group, [])
        if action == "accept":
            accepted.append(label)
            row_accepts += 1
            row_errors += label is False
            row_unlabeled += label is None
    active = [accepted for accepted in groups.values() if accepted]
    known_errors = sum(any(label is False for label in accepted) for accepted in active)
    missing_groups = sum(any(label is None for label in accepted) for accepted in active)
    best = upper_binomial_bound(known_errors, len(active), confidence)
    bound = best
    if missing_groups:
        # Missing labels cannot be treated as evidence of correct acceptance.
        bound = None
    report = {
        "rows": {"total": total, "accepted": row_accepts, "incorrect_acceptances": row_errors,
                 "unlabeled_acceptances": row_unlabeled},
        "groups": {"total": len(groups), "accepted": len(active), "with_incorrect_acceptance": known_errors,
                   "with_unlabeled_acceptances": missing_groups,
                   "coverage": len(active) / len(groups) if groups else None},
        "risk": {"unit": "any incorrect acceptance given a task group with any acceptance",
                 "scope": "single_prespecified_look",
                 "confidence": confidence, "target": target_risk, "upper_bound": bound,
                 "meets_target_under_sampling_assumptions": None if bound is None else bound <= target_risk},
    }
    if partial_labels:
        report["partial_label_risk"] = _partial_label_report(
            active, known_errors, best, target=target_risk, confidence=confidence,
        )
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Do not add tasks until the bound passes. Partial-label mode only "
               "permits revealing labels within the same frozen cohort.",
    )
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--target-risk", type=float, default=.05)
    parser.add_argument("--confidence", type=float, default=.95)
    parser.add_argument("--partial-labels", action="store_true",
                        help="Also bound risk under worst-case labels in a fixed, complete action log.")
    args = parser.parse_args()
    with args.jsonl.open(encoding="utf-8") as lines:
        report = audit((json.loads(s) for s in lines if s.strip()),
                       target_risk=args.target_risk, confidence=args.confidence,
                       partial_labels=args.partial_labels)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
