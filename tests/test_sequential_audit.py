from fractions import Fraction
from itertools import product
from math import comb

from experiments.sequential_audit import crossing_curve, schedules
from judgekit.audit import audit, upper_binomial_bound


def test_crossing_recursion_matches_direct_path_enumeration():
    thresholds = {2: 0, 4: 1, 5: 1}
    p = Fraction(3, 10)
    expected = []
    for n in range(1, 6):
        result = Fraction()
        for tape in product((0, 1), repeat=n):
            if any(sum(tape[:look]) <= k for look, k in thresholds.items() if look <= n):
                errors = sum(tape)
                result += p**errors * (1 - p)**(n - errors)
        expected.append(result)
    assert list(crossing_curve(60, thresholds, 5)) == expected


def test_nominal_boundary_matches_the_real_audit():
    fixed, ordinary, planned, mixture = schedules().values()
    assert fixed == {500: 16}
    assert planned == {100: 0, 200: 3, 350: 8, 500: 14}
    assert min(n for n, k in ordinary.items() if k >= 0) == 59
    assert min(n for n, k in mixture.items() if k >= 0) == 84
    for n, k in ordinary.items():
        if k >= 0:
            assert upper_binomial_bound(k, n) <= .05
        assert upper_binomial_bound(k + 1, n) > .05
    report = audit({"group": str(i), "action": "accept", "correct": True} for i in range(59))
    assert report["risk"]["meets_target_under_sampling_assumptions"]
    assert report["risk"]["scope"] == "single_prespecified_look"


def test_exact_crossing_matches_one_look_and_recovers_size_inflation():
    fixed, ordinary, planned, mixture = schedules().values()
    got = [list(crossing_curve(12, rule, 500))[-1] for rule in (fixed, ordinary, planned, mixture)]
    single = sum(comb(500, k) * 12**k * 188**(500 - k) for k in range(17))
    assert got[0] == Fraction(single, 200**500)
    assert got[1] > Fraction(1, 20)
    assert [f"{float(prob):.3%}" for prob in got] == ["0.311%", "6.743%", "0.462%", "1.208%"]
    assert list(crossing_curve(10, planned, 500))[-1] <= Fraction(1, 20)
    assert list(crossing_curve(10, mixture, 500))[-1] <= Fraction(1, 20)
