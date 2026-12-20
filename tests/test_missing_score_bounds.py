import pytest
from experiments.missing_score_bounds import paired_bounds


def test_shared_tapes_can_leave_the_comparison_unidentified():
    r = paired_bounds({"1": .9, "2": None}, {"1": .65, "2": .65})
    assert r["paired_mean_a_minus_b"] == pytest.approx((-.2, .30))
    assert r["scored_counts"] == [1, 2]
    assert r["identified_winner"] is None


def test_complete_scores_and_zero_are_valid():
    assert paired_bounds({"1": 0.0}, {"1": .1})["identified_winner"] == "b"
    with pytest.raises(ValueError):
        paired_bounds({"1": 1}, {"2": 1})
    with pytest.raises(ValueError):
        paired_bounds({"1": 1}, {"1": float("nan")})
