"""Exact off-line comparison of four ways to audit a frozen judge."""
from fractions import Fraction


HORIZON = 500
LOOKS = (100, 200, 350, 500)
DENOMINATOR = 200
RISKS = (12, 10, 5)  # 6%, 5%, 2.5%


def exact_threshold(n, qualifies):
    """Largest passing integer error count for a decreasing pass predicate."""
    lo, hi = -1, n + 1
    while hi - lo > 1:
        k = (lo + hi) // 2
        if qualifies(k):
            lo = k
        else:
            hi = k
    return lo


def binomial_threshold(n, reciprocal_alpha):
    """Upper bound <= 5%, using the exact null binomial lower tail."""
    mass = 190**n
    cumulative = 0
    maximum = 200**n
    for k in range(n + 1):
        cumulative += mass
        if reciprocal_alpha * cumulative > maximum:
            return k - 1
        if k < n:
            mass = mass * (n - k) * 10 // ((k + 1) * 190)
    return n


def mixture_threshold(n):
    """Equal mixture of LR alternatives 1% and 2.5%, versus 5%."""
    return exact_threshold(n, lambda k: (
        2**k * 198**(n - k) + 5**k * 195**(n - k)
        >= 40 * 10**k * 190**(n - k)
    ))


def schedules():
    ordinary = {n: binomial_threshold(n, 20) for n in range(1, HORIZON + 1)}
    return {
        "one look at 500": {500: ordinary[500]},
        "uncorrected after every group": ordinary,
        "four prespecified corrected looks": {n: binomial_threshold(n, 80) for n in LOOKS},
        "anytime likelihood-ratio mixture": {n: mixture_threshold(n) for n in ordinary},
    }


def crossing_curve(error_weight, thresholds, horizon):
    """Yield the exact probability of a first pass by each successive group.

    Independent Bernoulli group errors with risk error_weight / 200.
    The integer state carries only paths that have never passed.
    """
    live, hit, scale = [1], 0, 1
    for n in range(1, horizon + 1):
        hit *= DENOMINATOR
        scale *= DENOMINATOR
        following = [0] * (len(live) + 1)
        for k, mass in enumerate(live):
            following[k] += mass * (DENOMINATOR - error_weight)
            following[k + 1] += mass * error_weight
        cut = thresholds.get(n, -1) + 1
        hit += sum(following[:cut])
        following[:cut] = [0] * cut
        assert hit + sum(following) == scale
        live = following
        yield Fraction(hit, scale)


def main():
    print("Exact percentage passing by group 500 (synthetic IID accepted groups)")
    print(f"{'rule':38} {'6% risk':>10} {'5% risk':>10} {'2.5% risk':>10} {'2.5% by 200':>13}")
    for label, thresholds in schedules().items():
        curves = [list(crossing_curve(b, thresholds, HORIZON)) for b in RISKS]
        values = [curve[-1] for curve in curves] + [curves[-1][199]]
        print(f"{label:38}" + "".join(f"{float(value):{width}.3%}" for value, width in zip(values, (11, 11, 11, 14))))


if __name__ == "__main__":
    main()
