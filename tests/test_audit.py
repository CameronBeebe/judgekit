from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest

from judgekit.audit import audit, upper_binomial_bound


def row(group, label=True, action="accept"):
    return {"group": group, "action": action, "correct": label}


def test_group_counts_prevent_clones_from_certifying_risk():
    repeated = audit(row(f"task-{i // 10}") for i in range(80))
    independent = audit(row(f"task-{i}") for i in range(80))
    assert repeated["rows"] == independent["rows"]
    assert repeated["groups"]["accepted"] == 8
    assert repeated["risk"]["upper_bound"] == pytest.approx(.312343978)
    assert not repeated["risk"]["meets_target_under_sampling_assumptions"]
    assert independent["risk"]["upper_bound"] == pytest.approx(.0367541978)
    assert independent["risk"]["meets_target_under_sampling_assumptions"]


def test_point_estimate_and_coverage_are_not_a_certification():
    rows = [row("a"), row("a", False), row("b", None), row("c", action="abstain")]
    report = audit(rows)
    assert report["groups"]["with_incorrect_acceptance"] == 1
    assert report["groups"]["coverage"] == pytest.approx(2/3)
    assert report["risk"]["upper_bound"] is None
    assert report["risk"]["meets_target_under_sampling_assumptions"] is None
    assert audit([row("a", action="reject")])["risk"]["upper_bound"] is None


def test_confidence_bound_agrees_with_known_binomial_cases():
    # At p=1/2, P[Binomial(5,p) <= 1] = 6/32.
    assert upper_binomial_bound(1, 5, 1 - 6/32) == pytest.approx(.5)
    assert upper_binomial_bound(1, 1) == 1
    assert upper_binomial_bound(0, 58) > .05
    assert upper_binomial_bound(0, 59) < .05
    with pytest.raises(ValueError):
        upper_binomial_bound(3, 2)


def test_cli_keeps_the_held_out_group_denominator(tmp_path):
    source = tmp_path / "decisions.jsonl"
    source.write_text(json.dumps(row("one")) + "\n" + json.dumps(row("one")) + "\n")
    output = subprocess.check_output([sys.executable, "-m", "judgekit.audit", str(source)], text=True,
                                    cwd=Path(__file__).resolve().parents[1])
    assert json.loads(output)["groups"]["accepted"] == 1


def test_partial_labels_leave_default_unchanged_and_can_pass_with_one_unknown():
    rows = [row(str(i)) for i in range(119)] + [row("remaining", None)]
    default = audit(rows)
    report = audit(rows, partial_labels=True)
    partial = report.pop("partial_label_risk")
    assert report == default
    assert report["risk"]["upper_bound"] is None
    assert partial["accepted_tasks"] == 120
    assert partial["unresolved_tasks"] == 1
    assert partial["worst_case_upper_bound"] == pytest.approx(.038920847, abs=1e-7)
    assert partial["best_case_additional_labels_to_certify"] == 0
    assert partial["status"] == "passes_worst_case"


def test_labels_on_already_bad_tasks_do_not_change_the_endpoint():
    rows = [row(str(i)) for i in range(119)] + [row("bad", False)] + [row("bad", None)] * 7
    report = audit(rows, partial_labels=True)
    p = report["partial_label_risk"]
    assert report["groups"]["with_unlabeled_acceptances"] == 1
    assert p["known_bad_tasks"] == p["worst_case_bad_tasks"] == 1
    assert p["unresolved_tasks"] == 0
    assert p["status"] == "passes_worst_case"


def test_partial_label_budget_counts_whole_tasks_and_can_be_infeasible():
    rows = [row(str(i)) for i in range(116)]
    pending = [row(f"pending-{i}", None) for i, size in enumerate((1, 1, 2, 10))
               for _ in range(size)]
    p = audit(rows + pending, partial_labels=True)["partial_label_risk"]
    assert p["status"] == "labels_can_change_result"
    assert p["best_case_additional_labels_to_certify"] == 4
    p = audit(rows + [dict(r, correct=True) for r in pending[:4]] + pending[4:],
              partial_labels=True)["partial_label_risk"]
    assert p["status"] == "passes_worst_case"
    assert p["unresolved_tasks"] == 1
    rows[0], rows[1] = row("0", False), row("1", False)
    p = audit(rows + pending, partial_labels=True)["partial_label_risk"]
    assert p["status"] == "no_completion_can_certify"
    assert p["best_case_additional_labels_to_certify"] is None
    p = audit([row("r", action="reject")], partial_labels=True)["partial_label_risk"]
    assert p["status"] == "no_accepted_tasks"
    assert p["worst_case_upper_bound"] is None


def test_all_partial_snapshots_are_conservative_under_any_completion():
    for pattern in product((False, True, None), repeat=6):
        rows = [row(str(i // 2), x) for i, x in enumerate(pattern)]
        opts = dict(target_risk=.75, confidence=.8)
        p = audit(rows, partial_labels=True, **opts)["partial_label_risk"]
        attainable = set()
        for unknown in product((False, True), repeat=pattern.count(None)):
            fill = iter(unknown)
            completed = audit([dict(r, correct=next(fill)) if r["correct"] is None else r
                               for r in rows], **opts)
            attainable.add(completed["groups"]["with_incorrect_acceptance"])
            assert completed["risk"]["upper_bound"] <= p["worst_case_upper_bound"]
            if p["status"] == "passes_worst_case":
                assert completed["risk"]["meets_target_under_sampling_assumptions"]
            if p["status"] == "no_completion_can_certify":
                assert not completed["risk"]["meets_target_under_sampling_assumptions"]
        assert attainable == set(range(p["known_bad_tasks"], p["worst_case_bad_tasks"] + 1))


def test_partial_label_cli_requires_opt_in(tmp_path):
    source = tmp_path / "decisions.jsonl"
    source.write_text(json.dumps(row("one", None)) + "\n")
    args = [sys.executable, "-m", "judgekit.audit", str(source)]
    root = Path(__file__).resolve().parents[1]
    normal = json.loads(subprocess.check_output(args, text=True, cwd=root))
    report = json.loads(subprocess.check_output(args + ["--partial-labels"], text=True, cwd=root))
    assert report.pop("partial_label_risk")["status"] == "no_completion_can_certify"
    assert normal == report
