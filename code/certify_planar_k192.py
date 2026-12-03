"""Check the three-disk K=192 proof with exact rational arithmetic."""

from fractions import Fraction
from math import ceil, floor


# Number of positive Taylor terms beyond the constant term for exp(x).
TAYLOR_ORDER = 24
# Right-endpoint mesh for the normalized bump integral on [0, 1].
BUMP_CELLS = 32
# Mesh for the scaled radial transition [0, 1].
TRANSITION_CELLS = 256
# Outward rounding denominator for the printed rational bounds.
PRINT_DENOMINATOR = 10**6


def exp_negative_bounds(argument):
    """Enclose exp(-argument) for a nonnegative rational argument."""
    partial_sum = term = Fraction(1)
    for order in range(1, TAYLOR_ORDER + 1):
        term *= argument / order
        partial_sum += term
    upper = 1 / partial_sum
    # The first omitted term bounds the tail via a geometric majorant.
    ratio = argument / (TAYLOR_ORDER + 2)
    if ratio >= 1:
        return Fraction(0), upper
    omitted = term * argument / (TAYLOR_ORDER + 1)
    lower = 1 / (partial_sum + omitted / (1 - ratio))
    return lower, upper


def bump_area_lower():
    """Bound the normalized half-bump integral by a lower Riemann sum."""
    integral = Fraction(0)
    # The decreasing integrand vanishes at the final endpoint.
    for index in range(1, BUMP_CELLS):
        point = Fraction(index, BUMP_CELLS)
        lower, _ = exp_negative_bounds(point**2 / (1 - point**2))
        integral += lower
    return integral / BUMP_CELLS


def cutoff_value_upper(point):
    """Bound the smooth step value from above at a rational point."""
    if point == 0 or point == 1:
        return point
    logit = 1 / (1 - point) - 1 / point
    exp_lower, exp_upper = exp_negative_bounds(abs(logit))
    if logit < 0:
        return exp_upper / (1 + exp_upper)
    return 1 / (1 + exp_lower)


def cutoff_slope_upper(point):
    """Bound the s-derivative of the width-1/24 radial cutoff."""
    if point == 0 or point == 1:
        return Fraction(0)
    logit = 1 / (1 - point) - 1 / point
    _, exp_upper = exp_negative_bounds(abs(logit))
    logit_slope = 1 / point**2 + 1 / (1 - point)**2
    return min(Fraction(48), 24 * logit_slope * exp_upper / (1 + exp_upper)**2)


def transition_bounds(response_bound, cross_bound):
    """Enclose the two pair-drift envelopes on the entire radial transition."""
    positive_bounds, negative_bounds = [], []
    midpoint = Fraction(1, 2)
    for index in range(TRANSITION_CELLS):
        left = Fraction(index, TRANSITION_CELLS)
        right = Fraction(index + 1, TRANSITION_CELLS)
        cutoff = cutoff_value_upper(right)
        # The slope is symmetric and decreases away from the midpoint.
        slope = cutoff_slope_upper(min(max(midpoint, left), right))
        scale = slope / (1 - slope * response_bound)
        beta = scale * response_bound
        offset = Fraction(7, 12) + left / 24
        baseline = -offset + (Fraction(1, 3) + 2 * response_bound) * cutoff
        positive_bounds.append(baseline + scale * cross_bound * cutoff)
        negative_bounds.append(baseline + beta * (offset + cutoff / 3))
    return max(positive_bounds), max(negative_bounds)


def main():
    """Verify the proof's rational margins and print bounds for reproduction."""
    area = bump_area_lower()
    # pi < 22/7 gives this strict upper bound on the fast period 2*pi/192.
    period = Fraction(11, 336)
    primitive = period / 6
    convolution = period * primitive / (4 - period)
    response_bound = Fraction(1, 180)
    cross_bound = Fraction(7, 1000)
    bump_height = Fraction(7, 2)
    cross = bump_height * (17 * period / 288 + convolution)
    if area <= 2 / bump_height or primitive + convolution >= response_bound or cross >= cross_bound:
        raise ArithmeticError("The bump or periodic-response bounds failed")
    positive, negative = transition_bounds(response_bound, cross_bound)
    if max(positive, negative) >= -Fraction(1, 50):
        raise ArithmeticError("The proper-pair radial drift bound failed")
    print(f"Normalized half-bump area >= {floor(area * PRINT_DENOMINATOR)}/{PRINT_DENOMINATOR}")
    print(f"Bump height < {bump_height}")
    print(f"Row response and full-orbit offset < {response_bound}")
    print(f"Cross-row product < {cross_bound}")
    print(f"Positive-numerator pair drift <= {ceil(positive * PRINT_DENOMINATOR)}/{PRINT_DENOMINATOR}")
    print(f"Nonpositive-numerator pair drift <= {ceil(negative * PRINT_DENOMINATOR)}/{PRINT_DENOMINATOR}")
    print(f"Orbit squared-radius enclosure: ({Fraction(1, 4) - response_bound}, "
          f"{Fraction(1, 4) + response_bound})")
    print("PASS: all rational bounds for the analytic K=192 certificate")


if __name__ == "__main__":
    main()
