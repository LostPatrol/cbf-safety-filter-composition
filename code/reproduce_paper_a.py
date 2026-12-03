#!/usr/bin/env python3
"""Independently reproduce Paper A's first-order examples and draw figures from CSV."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize


# Fixed references for the three-sphere test and seeded cross-solver comparison.
CENTERS = np.array([[3, 1, 0], [3, -.5, np.sqrt(3) / 2], [3, -.5, -np.sqrt(3) / 2]])
SUBSETS = tuple(indices for count in range(1, 4) for indices in combinations(range(3), count))
SEED = 20261201
QP_TOL = 2e-9
BLUE, GOLD, GRAY = "#00689b", "#b45915", "#6f7680"


def label(indices):
    """Use one-based constraint IDs in the raw data."""
    return "".join(str(i + 1) for i in indices)


def write_csv(path, header, rows):
    """Write headers and full-precision numeric entries."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def solve_active_qp(nominal, normals, bounds):
    """Solve a small Euclidean QP by testing independent KKT supports."""
    if np.all(normals @ nominal >= bounds - QP_TOL):
        return nominal
    for count in range(1, min(normals.shape) + 1):
        for active in combinations(range(len(bounds)), count):
            rows = normals[list(active)]
            try:
                multipliers = np.linalg.solve(rows @ rows.T, bounds[list(active)] - rows @ nominal)
            except np.linalg.LinAlgError:
                continue
            candidate = nominal + rows.T @ multipliers
            if np.all(multipliers >= -QP_TOL) and np.all(normals @ candidate >= bounds - QP_TOL):
                return candidate
    raise RuntimeError("No feasible QP support found")


def feasible_hull_faces(centers, point):
    """Yield closest points on affine faces whose barycentric coordinates are feasible."""
    for size in range(1, len(centers) + 1):
        for face in combinations(range(len(centers)), size):
            anchor = centers[face[0]]
            directions = (centers[list(face[1:])] - anchor).T
            coeff = np.linalg.lstsq(directions, point - anchor, rcond=None)[0]
            if np.all(coeff >= -QP_TOL) and 1 - sum(coeff) >= -QP_TOL:
                yield anchor + directions @ coeff


def sphere_barriers(point, centers):
    """Return sphere barriers and their control normals."""
    relative = point - centers
    return np.einsum("ij,ij->i", relative, relative) - 2, 2 * relative


def sphere_velocity(point, centers, use_hull):
    """Evaluate either independent KKT enumeration or the common-offset formula."""
    if not use_hull:
        h, normals = sphere_barriers(point, centers)
        return solve_active_qp(-point, normals, -h)
    offset = (point @ point - 8) / 2
    if offset <= 0:
        return -point
    closest = min(feasible_hull_faces(centers, point), key=lambda x: np.linalg.norm(point - x))
    direction = point - closest
    return -point + offset * direction / (direction @ direction)


def reproduce_spheres(out):
    """Compare two QPs and ODE integrators for all seven enabled subfamilies."""
    rng = np.random.default_rng(SEED)
    times = np.linspace(0, 30, 1001)
    starts = {"axis": [5., 0., 0.], "off_axis": [5., .06, -.04]}
    rows, summaries = [], []
    qp_error = 0.
    for indices in SUBSETS:
        centers = CENTERS[list(indices)]
        accepted = 0
        while accepted < 30:
            point = rng.uniform(-6, 6, 3)
            if np.min(sphere_barriers(point, centers)[0]) < 0:
                continue
            error = np.linalg.norm(sphere_velocity(point, centers, False) - sphere_velocity(point, centers, True))
            qp_error = max(qp_error, error)
            accepted += 1
        for start_name, initial in starts.items():
            first = solve_ivp(lambda _, p: sphere_velocity(p, centers, False), (0, 30), initial,
                              t_eval=times, method="RK45", rtol=2e-10, atol=2e-12, max_step=.15)
            second = solve_ivp(lambda _, p: sphere_velocity(p, centers, True), (0, 30), initial,
                               t_eval=times, method="DOP853", rtol=1e-11, atol=1e-13, max_step=.2)
            assert first.success and second.success
            cross = float(np.max(np.linalg.norm(first.y - second.y, axis=0)))
            points = first.y.T
            h = np.array([sphere_barriers(p, CENTERS)[0] for p in points])
            distances = np.linalg.norm(points, axis=1)
            enabled = h[:, list(indices)].min(axis=1)
            exact_error = ""
            if len(indices) == 3 and start_name == "axis":
                exact_error = float(np.max(np.abs(points[:, 0] - (3 + np.sqrt(1 + 3 * np.exp(-times))))))
                assert exact_error < 1e-8
            assert cross < 2e-7 and enabled.min() > -1e-8
            assert abs(distances[-1] - (4 if len(indices) == 3 else 0)) < 1e-8
            summaries.append((start_name, label(indices), distances[-1], enabled.min(), h.min(), cross, exact_error))
            rows.extend((label(indices), start_name, t, *p, r, active_h, *all_h)
                        for t, p, r, active_h, all_h in zip(times, points, distances, enabled, h))
    assert qp_error < 1e-8
    write_csv(out / "spheres.csv", ("subset", "initial", "t", "x", "y", "z", "distance", "min_enabled_h",
                                   "h1", "h2", "h3"), rows)
    write_csv(out / "spheres_summary.csv", ("initial", "subset", "final_distance", "min_enabled_h",
                                          "min_all_h", "max_solver_distance", "axis_exact_error"), summaries)
    return {"cases": len(summaries), "qp_cases": 30 * len(SUBSETS), "max_qp_distance": qp_error,
            "max_solver_distance": max(row[5] for row in summaries),
            "axis_exact_error": next(row[6] for row in summaries if row[6] != ""),
            "methods": ["RK45, rtol=2e-10, atol=2e-12, max_step=.15",
                        "DOP853, rtol=1e-11, atol=1e-13, max_step=.2"]}


def smooth_step(value):
    """Return the smooth unit step and its derivative on the scaled interval."""
    if value <= 0:
        return 0., 0.
    if value >= 1:
        return 1., 0.
    left, right = np.exp(-1 / value), np.exp(-1 / (1 - value))
    step = left / (left + right)
    return step, left * right / (left + right)**2 * (1 / value**2 + 1 / (1 - value)**2)


def unit_bump(value):
    """Evaluate the compactly supported smooth profile on (-1,1)."""
    margin = 1 - np.asarray(value)**2
    return np.exp(-1 / np.maximum(margin, 1e-14))


class PlanarExample:
    """Evaluate the patched scalar-input QP for the m=3 fixed-plant construction."""

    def __init__(self, *, phase_grid=8192, tight_cap=False):
        """Fix all numerical parameters and tabulate the periodic filter response."""
        self.m, self.k, self.a, self.grid = 3, 192, 8., phase_grid
        self.mean_s = .25
        self.lower_s = self.mean_s - 1 / (4 * self.m)
        self.width_s = 1 / (8 * self.m)
        self.core_offset = .75 - 1 / self.m
        self.half_arc = np.pi / (2 * self.m)
        self.scale = 4 / quad(unit_bump, -1, 1, epsabs=1e-13, epsrel=1e-13)[0]
        self.bump_bound = self.scale * np.exp(-1)
        self.switch_s = self.bump_bound + 3
        self.radius = np.sqrt(2 + self.switch_s + 1 + 2 * np.sqrt(2 * (self.switch_s + 1)))
        # The smaller cap certifies the same continuous feedback for these plotted disks.
        self.input_bound = 15. if tight_cap else self.a + 8 * (self.bump_bound + 1) + 1
        self.phases = 2 * np.pi * np.arange(self.m) / self.m
        self.centers = np.column_stack([np.cos(self.phases), np.sin(self.phases)])
        self.fast_phase = 2 * np.pi * np.arange(self.grid) / self.grid
        frequency = np.fft.fftfreq(self.grid, 1 / self.grid)
        filtered = self.response(1 / self.m - self.bump(self.fast_phase), frequency)
        self.q = CubicSpline(np.r_[self.fast_phase, 2 * np.pi], np.r_[filtered, filtered[0]], bc_type="periodic")
        total_bump = self.bump(self.fast_phase[:, None] - self.phases).sum(axis=1)
        self.periodic_profile = self.mean_s + self.response(total_bump - 1, frequency)

    def bump(self, phase):
        """Evaluate the rotated bump using a common fast-phase profile."""
        z = ((phase + np.pi) % (2 * np.pi) - np.pi) / self.half_arc
        return self.scale * unit_bump(z)

    def response(self, value, frequency):
        """Solve the periodic equation q' + q = value on the Fourier grid."""
        return np.fft.ifft(np.fft.fft(value) / (1 + 1j * self.k * frequency)).real

    def barrier_rows(self, theta, s):
        """Return h, its radial derivative and h + partial_theta h for each disk."""
        chi, derivative = smooth_step((s - self.lower_s) / self.width_s)
        phase = (self.k * theta - self.phases) % (2 * np.pi)
        q = self.q(phase)
        inner = self.core_offset + s + chi * q
        inner_s = 1 + derivative * q / self.width_s
        inner_slack = self.core_offset + s + chi * (1 / self.m - self.bump(phase))
        if s <= self.switch_s:
            return inner, inner_s, inner_slack
        sigma, sigma_s = smooth_step(s - self.switch_s)
        direction = np.array([np.cos(theta), np.sin(theta)])
        quarter_turn = np.array([-direction[1], direction[0]])
        root_s = np.sqrt(s)
        radial = self.centers @ direction
        outer = self.radius**2 - 1 - s + 2 * root_s * radial
        outer_s = -1 + radial / root_s
        outer_slack = outer + 2 * root_s * (self.centers @ quarter_turn)
        return ((1 - sigma) * inner + sigma * outer,
                (1 - sigma) * inner_s + sigma * outer_s + sigma_s * (outer - inner),
                (1 - sigma) * inner_slack + sigma * outer_slack)

    def control(self, theta, s, indices):
        """Project zero onto the scalar feasible control interval, including the cap."""
        h, h_s, slack = self.barrier_rows(theta, s)
        lo, hi = -self.input_bound, self.input_bound
        for i in indices:
            coeff = 2 * s * h_s[i]
            if coeff > 1e-12:
                lo = max(lo, self.a - slack[i] / coeff)
            elif coeff < -1e-12:
                hi = min(hi, self.a - slack[i] / coeff)
            else:
                assert slack[i] > 0
        assert lo <= hi, (theta, s, indices, lo, hi)
        return min(max(0., lo), hi), h

    def quadrature_initial(self):
        """Evaluate the stable periodic initial value independently using quadrature."""
        ends = sorted((self.phases[:, None] + [-self.half_arc, self.half_arc]).ravel() % (2 * np.pi))
        integrand = lambda phi: np.exp(phi / self.k) * (self.bump(phi - self.phases).sum() - 1)
        integral = quad(integrand, 0, 2 * np.pi, points=ends, epsabs=1e-12, epsrel=1e-12)[0]
        return self.mean_s + integral / (self.k * np.expm1(2 * np.pi / self.k))


def reproduce_planar(out, *, refine=False, tight_cap=False):
    """Test all patched subsets and the full Poincare return against independent references."""
    # The audit doubles the phase grid, time output grid and both step caps.
    resolution = 2 if refine else 1
    model = PlanarExample(phase_grid=8192 * resolution, tight_cap=tight_cap)
    horizon = 2 * np.pi
    period = horizon / model.k
    max_step = period / (24 * resolution)
    return_max_step = period / (192 * resolution)
    initial_cycle = model.quadrature_initial()
    reference = model.periodic_profile
    assert abs(initial_cycle - reference[0]) < 1e-10
    assert reference.min() > model.lower_s + model.width_s
    times = np.linspace(0, horizon, 1500 * resolution + 1)
    full = tuple(range(model.m))

    def radial(t, state, indices):
        """Integrate squared radius while the known angular speed is one."""
        return [2 * s * (model.control(t, s, indices)[0] - model.a) for s in state]

    # Resolve one fast return at high accuracy, then compose that affine map K times.
    pair = solve_ivp(lambda t, y: radial(t, y, full), (0, period), [initial_cycle, initial_cycle + .01],
                     method="DOP853", rtol=3e-12, atol=1e-14, max_step=return_max_step)
    assert pair.success
    fast_error = abs(pair.y[0, -1] - initial_cycle)
    fast_multiplier = (pair.y[1, -1] - pair.y[0, -1]) / .01
    multiplier = fast_multiplier**model.k
    periodic_error = fast_error * (1 - multiplier) / (1 - fast_multiplier)
    assert periodic_error < 2e-8 and abs(multiplier - np.exp(-horizon)) < 2e-7, (periodic_error, multiplier)
    write_csv(out / "cycle_profile.csv", ("fast_phase", "s"), zip(model.fast_phase, reference))

    rows, summaries = [], []
    rng = np.random.default_rng(SEED)
    scalar_error = 0.

    def nominal_entry(_, state):
        """Stop once the inward trajectory is within the exactly nominal region."""
        return state[0] - .005

    nominal_entry.terminal = True
    nominal_entry.direction = -1
    for indices in SUBSETS:
        # Include all three radial regions and points in the two blending intervals.
        probes = [model.lower_s / 2, model.lower_s + model.width_s / 2, .4,
                  model.switch_s + .5, model.switch_s + 1.2]
        for s in probes:
            for theta in rng.uniform(0, horizon, 4):
                u, _ = model.control(theta, s, indices)
                _, h_s, slack = model.barrier_rows(theta, s)
                coeff = 2 * s * h_s[list(indices)]
                offset = slack[list(indices)] - coeff * model.a
                solver = minimize(lambda z: .5 * z[0]**2, [0.], jac=lambda z: z, method="SLSQP",
                                  bounds=[(-model.input_bound, model.input_bound)],
                                  constraints=[{"type": "ineq", "fun": lambda z: coeff * z[0] + offset,
                                                "jac": lambda z: coeff[:, None]}], options={"ftol": 1e-11})
                error = abs(u - solver.x[0])
                assert error < 2e-7 and np.min(coeff * solver.x[0] + offset) > -1e-8, solver.message
                scalar_error = max(scalar_error, error)
        for start_name, initial in (("inner", .31), ("patched", model.switch_s + .7)):
            runs = solve_ivp(lambda t, y: radial(t, y, indices), (0, horizon), [initial],
                             dense_output=True, events=nominal_entry,
                             method="DOP853", rtol=3e-11, atol=1e-13, max_step=max_step)
            assert runs.success
            stop = runs.t[-1]
            states = runs.sol(np.minimum(times, stop))[0]
            states[times > stop] = runs.y[0, -1] * np.exp(-2 * model.a * (times[times > stop] - stop))
            decoded = [(t, s, *model.control(t, s, indices)) for t, s in zip(times, states)]
            min_h = min(h[list(indices)].min() for _, _, _, h in decoded)
            assert min_h > 0
            if indices != full:
                assert states[-1] < 1e-10
            else:
                assert abs(states[-1] - initial_cycle) < .04
            rows.extend((label(indices), start_name, t, s, u, h[list(indices)].min()) for t, s, u, h in decoded)
            summaries.append((start_name, label(indices), states[-1], min_h))
    write_csv(out / "planar.csv", ("subset", "initial", "t", "s", "u", "min_enabled_h"), rows)
    write_csv(out / "planar_summary.csv", ("initial", "subset", "final_s", "min_enabled_h"), summaries)
    return {"m": model.m, "K": model.k, "a": model.a, "U": model.input_bound, "disk_radius": model.radius,
            "patch_start_s": model.switch_s, "phase_grid": model.grid, "trajectory_cases": len(summaries),
            "s_star_range": [float(reference.min()), float(reference.max())],
            "quadrature_vs_fft_at_zero": float(abs(initial_cycle - reference[0])), "periodic_return_error": periodic_error,
            "fast_return_error": fast_error, "return_max_step": return_max_step,
            "measured_multiplier": multiplier, "exact_multiplier": np.exp(-horizon),
            "slsqp_cases": 20 * len(SUBSETS), "max_slsqp_difference": scalar_error,
            "method": f"DOP853, rtol=3e-11, atol=1e-13, max_step={max_step}",
            "illustration": "Finite-time runs use K=192. The analytic theorem gives a conservative sufficient K bound."}


def plot(out):
    """Rebuild both figures by reading the exported samples rather than integrator state."""
    matplotlib.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                                "legend.frameon": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    sphere = np.genfromtxt(out / "spheres.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    on_axis = sphere[sphere["initial"] == "axis"]
    for indices in SUBSETS:
        values = on_axis[on_axis["subset"] == int(label(indices))]
        color = (GRAY, GOLD, BLUE)[len(indices) - 1]
        legend = {"1": "One enabled", "12": "Two enabled", "123": "Three enabled"}.get(label(indices))
        options = dict(color=color, lw=1.8, linestyle=("--", "-.", "-")[len(indices) - 1])
        axes[0].plot(values["t"], values["distance"], label=legend, **options)
        all_barriers = np.minimum.reduce([values["h1"], values["h2"], values["h3"]])
        axes[1].plot(values["t"], all_barriers, **options)
    axes[0].set(xlim=(0, 8), ylim=(-.15, 5.2), xlabel="Time", ylabel="Distance to target")
    axes[1].set(xlim=(0, 8), xlabel="Time", ylabel="Minimum over all three barriers")
    axes[1].axhline(0, color="black", lw=.65)
    axes[0].legend(loc="center right", fontsize=8)
    fig.savefig(out / "spherical_subfamilies.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    planar = np.genfromtxt(out / "planar.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    inner = planar[planar["initial"] == "inner"]
    for indices in SUBSETS:
        values = inner[inner["subset"] == int(label(indices))]
        if len(indices) < 3:
            axes[0].plot(values["t"], values["s"], color=GRAY, lw=.9, label="Proper subsets" if indices == (0,) else None)
        else:
            axes[0].plot(values["t"], values["s"], color=BLUE, lw=1.6, label="Full family")
    axes[0].set(xlim=(0, 2.5), xlabel="Time", ylabel=r"Squared radius $s$")
    axes[0].legend(loc="center right", fontsize=8)
    profile = np.genfromtxt(out / "cycle_profile.csv", delimiter=",", names=True)
    axes[1].plot(profile["fast_phase"] / (2 * np.pi), 1e3 * (profile["s"] - .25), color=BLUE, lw=1.6)
    axes[1].set(xlim=(0, 1), xlabel=r"Fast phase $K\theta/(2\pi)$", ylabel=r"$10^3(s_\star-1/4)$")
    axes[1].axhline(0, color="black", lw=.65)
    fig.savefig(out / "fixed_plant_cycle.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    """Run both reproductions and write machine-readable settings and diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figures-only", action="store_true")
    parser.add_argument("--refine-planar", action="store_true", help="Double the planar phase and time resolutions")
    parser.add_argument("--tight-planar-cap", action="store_true", help="Apply the certified planar input cap of 15")
    args = parser.parse_args()
    if args.output is None:
        if args.refine_planar or args.tight_planar_cap:
            parser.error("provide --output for planar audit variants")
        args.output = Path(__file__).resolve().parents[1] / "results" / "paper_a"
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.figures_only:
        meta = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                "matplotlib": matplotlib.__version__, "seed": SEED}
        meta["spheres"] = reproduce_spheres(args.output)
        print(json.dumps(meta["spheres"], indent=2), flush=True)
        meta["planar"] = reproduce_planar(args.output, refine=args.refine_planar, tight_cap=args.tight_planar_cap)
        print(json.dumps(meta["planar"], indent=2), flush=True)
        (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    plot(args.output)


if __name__ == "__main__":
    main()
