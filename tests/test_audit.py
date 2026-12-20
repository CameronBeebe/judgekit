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
