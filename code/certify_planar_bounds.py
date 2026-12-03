"""Check the uniform linear frequency bound and the two planar cap estimates."""

from fractions import Fraction as F
from math import ceil, floor

from certify_planar_k192 import cutoff_slope_upper, cutoff_value_upper, exp_negative_bounds


# pi < 22/7 and K >= 100*m give m*T <= 11/175.
PERIOD_TIMES_SIZE = F(11, 175)
# Response slopes in units of T/m for a single row and all rows.
ROW_RESPONSE = F(101, 200)
FULL_RESPONSE = F(44, 125)
# Remaining cross terms in the two branch bounds, in units of T/m.
POSITIVE_CROSS = F(21, 200)
NONPOSITIVE_CROSS = ROW_RESPONSE + FULL_RESPONSE
# Common bump height and certified drift per omitted fraction.
BUMP_HEIGHT = F(10, 3)
DRIFT = F(1, 20)
# Right-endpoint mesh for the bump integral and mesh for the cutoff.
BUMP_CELLS = 256
CUTOFF_CELLS = 512
# Report interval endpoints on an outward-rounded rational grid.
PRINT_SCALE = 10**6


def bump_area_lower():
    """Check the normalized half-bump integral using its decreasing integrand."""
    total = 0
    for index in range(1, BUMP_CELLS):
        point = F(index, BUMP_CELLS)
        value, _ = exp_negative_bounds(point**2 / (1 - point**2))
        total += floor(value * PRINT_SCALE)
    return F(total, BUMP_CELLS * PRINT_SCALE)


def response_error(period_times_size, size):
    """Bound the smoothing corrections in units of the individual period divided by size."""
    period = period_times_size / size
    short_period = period / size
    row_error = period / (2 * (4 - period))
    full_error = F(7, 20) * short_period / (4 - short_period)
    return row_error, full_error


def cutoff_cells():
    """Yield exact endpoints and upper bounds for the step and its normalized slope."""
    for index in range(CUTOFF_CELLS):
        left = F(index, CUTOFF_CELLS)
        right = F(index + 1, CUTOFF_CELLS)
        nearest = min(max(F(1, 2), left), right)
        yield left, right, cutoff_value_upper(right), cutoff_slope_upper(nearest) / 24


def drift_bounds():
    """Check reduced drift inequalities simultaneously for all proper subfamilies."""
    # Rows specify minimum omissions, the critical retained count minus one,
    # minimum family size, and a bound on min(|I|, omissions+1)/m.
    cases = ((1, 1, 3, F(2, 3)), (1, 2, 4, F(1, 2)), (1, 3, 5, F(2, 5)), (2, None, 4, F(3, 5)))
    bounds = [[F(-10), F(-10)] for _ in cases]
    for left, right, cutoff, slope in cutoff_cells():
        for index, (omissions, other_rows, min_size, mass) in enumerate(cases):
            factor = 8 * PERIOD_TIMES_SIZE * slope / (1 - 8 * PERIOD_TIMES_SIZE * ROW_RESPONSE * slope / min_size)
            positive_numerator = max(0, (BUMP_HEIGHT - F(1, min_size)) * cutoff - 1 + (F(5, 4) - left / 8) / min_size)
            nonpositive_numerator = 1 - (F(5, 4) - right / 8 - cutoff) / min_size if index < 2 else F(1)
            for sign, (cross, numerator) in enumerate(((POSITIVE_CROSS, positive_numerator),
                                                        (NONPOSITIVE_CROSS, nonpositive_numerator))):
                retained_minus_one = other_rows if other_rows is not None else omissions + cross / ROW_RESPONSE
                pair_factor = min(ROW_RESPONSE * retained_minus_one, ROW_RESPONSE * omissions + cross)
                margin = ((1 - DRIFT) * omissions - F(1, 4) + left / 8 + (1 - cutoff) * retained_minus_one
                          - mass * ROW_RESPONSE * PERIOD_TIMES_SIZE * cutoff)
                bounds[index][sign] = max(bounds[index][sign], factor * numerator * pair_factor - margin)
    return bounds


def control_and_orbit_bounds():
    """Check the excess inputs on the full transition and the improved K=192 orbit enclosure."""
    general, plotted = F(0), F(0)
    for left, _, cutoff, slope in cutoff_cells():
        # The general quotient is bounded at the worst size m=2.
        for size, response, name in ((2, ROW_RESPONSE * PERIOD_TIMES_SIZE / 4, "general"),
                                     (3, F(1, 180), "plotted")):
            squared_radius = F(1, 4) - (2 - left) / (8 * size)
            numerator = max(0, (BUMP_HEIGHT - F(1, size)) * cutoff - F(3, 4) + F(1, size) - squared_radius)
            denominator = 2 * squared_radius * (1 - 8 * size * slope * response)
            bound = numerator / denominator
            if name == "general":
                general = max(general, bound)
            else:
                plotted = max(plotted, bound)
    # With the cutoff fully on, the speed endpoint is (B-3/4-s), attained at s >= c_m.
    general = max(general, (BUMP_HEIGHT - F(3, 4) - F(3, 16)) / (2 * F(3, 16)))
    plotted = max(plotted, (BUMP_HEIGHT - F(3, 4) - F(5, 24)) / (2 * F(5, 24)))
    # The full forcing in the plotted model has period 2*pi/(192*3).
    plotted_period = F(11, 1008)
    orbit_offset = F(7, 20) * plotted_period / (1 - plotted_period / 4)
    return general, plotted, orbit_offset


def main():
    """Verify all claimed strict rational inequalities and print their margins."""
    area = bump_area_lower()
    individual_error, full_error = response_error(PERIOD_TIMES_SIZE, 2)
    pair_errors = sum(response_error(PERIOD_TIMES_SIZE, 3))
    if (area <= 2 / BUMP_HEIGHT or F(1, 2) + individual_error >= ROW_RESPONSE
            or F(7, 20) + full_error >= FULL_RESPONSE or F(1, 10) + pair_errors >= POSITIVE_CROSS
            or 1 + NONPOSITIVE_CROSS / ROW_RESPONSE >= 3 or 1 + POSITIVE_CROSS / ROW_RESPONSE >= 3):
        raise ArithmeticError("The bump, response, or case reduction inequalities failed")
    if (1 - 8 * ROW_RESPONSE * PERIOD_TIMES_SIZE <= F(7, 10)
            or FULL_RESPONSE * PERIOD_TIMES_SIZE >= F(9, 400)):
        raise ArithmeticError("The row slope or full response bound failed")
    bounds = drift_bounds()
    if any(value >= 0 for row in bounds for value in row):
        raise ArithmeticError(f"The linear-frequency drift certificate failed: {bounds}")
    general, plotted, orbit_offset = control_and_orbit_bounds()
    if general >= F(31, 4) or plotted >= F(27, 4) or orbit_offset >= F(1, 260):
        raise ArithmeticError("A tightened input or orbit bound failed")
    # Rational upper bounds for the two square-root coefficients in the disk residual.
    error_radius = F(19, 20)
    center_coefficient, gradient_coefficient = F(71, 10), F(81, 20)
    if (center_coefficient**2 <= 50 or 4 * gradient_coefficient**2 <= 65
            or error_radius + (center_coefficient + gradient_coefficient * error_radius)**2 / 15 >= 9):
        raise ArithmeticError("The canonical-disk perturbation bound failed")
    print(f"Normalized half-bump area >= {floor(area * PRINT_SCALE)}/{PRINT_SCALE}, height < {BUMP_HEIGHT}")
    for label, row in zip(("m=3", "m=4 with one omitted", "m>=5 with one omitted", "at least two omitted"), bounds):
        print(f"{label}, positive and nonpositive drift residual upper bounds: "
              + ", ".join(f"{ceil(value * PRINT_SCALE)}/{PRINT_SCALE}" for value in row))
    print(f"Excess input upper bounds, general and plotted: {ceil(general * PRINT_SCALE)}/{PRINT_SCALE}, "
          f"{ceil(plotted * PRINT_SCALE)}/{PRINT_SCALE}")
    print(f"Plotted orbit offset < 1/260; exact rational comparison used {orbit_offset}")
    print(f"Canonical-disk value and gradient perturbation radius >= {error_radius}")
    print("PASS: uniform K >= 100*m, drift <= -(m-|I|)/(20*m), and both reduced input caps")


if __name__ == "__main__":
    main()
