"""Public-mechanism quadrature and receiver-independent fixed-certificate decoding."""

import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize

R = 160.0
STEP = 70.0
SMAX = 42.0
THRESHOLDS = np.array([-105.0, -35.0, 35.0, 105.0])
SIGMAS = (0.0, 14.0, 42.0)
POWERS = (0.0, 1.0, 3.0)
MODELS = [(s, p) for s in SIGMAS for p in POWERS]
METHODS = (
    "raw",
    "top1",
    "projected_top1",
    "nominal_bayes",
    "pooled_bayes",
    "half_shrink",
    "ordinary_minimax_risk",
    "ordinary_minimax_regret",
    "guarded_regret",
)
ORBITS = ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))


def quantize(points):
    points = np.asarray(points, float)
    ij = np.searchsorted(THRESHOLDS, points, side="left")
    return (ij[..., 1] * 5 + ij[..., 0]).astype(np.int64)


def grid_point(label):
    return STEP * np.array([label % 5 - 2, label // 5 - 2], float)


def project_disk(point):
    point = np.asarray(point, float)
    return point * min(1.0, R / max(np.linalg.norm(point), 1e-30))


def rectangle(label, s=SMAX):
    intervals = np.array([[-np.inf, -105], [-105, -35], [-35, 35], [35, 105], [105, np.inf]])
    lo = np.maximum(-R, intervals[[label % 5, label // 5], 0] - s)
    hi = np.minimum(R, intervals[[label % 5, label // 5], 1] + s)
    return lo, hi


def support_radius(label, output):
    """Exact farthest distance over disk intersected with an outer rectangle."""
    u = np.asarray(output)
    lo, hi = rectangle(label)
    candidates = []

    def add(p):
        p = np.asarray(p)
        if np.all(p >= lo - 1e-8) and np.all(p <= hi + 1e-8) and np.linalg.norm(p) <= R + 1e-8:
            candidates.append(p)

    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            add([x, y])
        y = np.sqrt(max(0.0, R * R - x * x))
        add([x, y])
        add([x, -y])
    for y in (lo[1], hi[1]):
        x = np.sqrt(max(0.0, R * R - y * y))
        add([x, y])
        add([-x, y])
    if np.linalg.norm(u) > 1e-14:
        add(-R * u / np.linalg.norm(u))
    else:
        for a in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
            add([R * np.cos(a), R * np.sin(a)])
    assert candidates
    return float(np.max(np.linalg.norm(np.asarray(candidates) - u, axis=1)))


def quadrature(nr, na, nv, nva):
    roots, weights = leggauss(nr)
    radius = (roots + 1) * R / 2
    angles = (np.arange(na) + 0.5) * 2 * np.pi / na
    points = (
        radius[:, None, None] * np.stack([np.cos(angles), np.sin(angles)], axis=1)[None, :, :]
    ).reshape(-1, 2)
    radial_weights = {
        p: np.repeat(weights * R / 2 * (p + 1) / R * (radius / R) ** p, na) / na for p in POWERS
    }
    nu_roots, nu_weights = leggauss(nv)
    nu_angles = (np.arange(nva) + 0.5) * 2 * np.pi / nva
    joint = []
    for s in SIGMAS:
        likelihood = np.zeros((25, len(points)))
        if s == 0:
            likelihood[quantize(points), np.arange(len(points))] = 1
        else:
            for ur, wr in zip(nu_roots, nu_weights):
                rr = s * np.sqrt((ur + 1) / 2)
                for angle in nu_angles:
                    shift = rr * np.array([np.cos(angle), np.sin(angle)])
                    labels = quantize(points + shift)
                    likelihood[labels, np.arange(len(points))] += wr / 2 / nva
        assert np.max(np.abs(likelihood.sum(axis=0) - 1)) < 1e-12
        for p in POWERS:
            joint.append(likelihood * radial_weights[p][None, :])
    return points, np.asarray(joint)


def geometric_median(points, weights):
    weights = weights / weights.sum()
    u = weights @ points
    for _ in range(1200):
        distances = np.maximum(np.linalg.norm(points - u, axis=1), 1e-10)
        w = weights / distances
        nxt = w @ points / w.sum()
        if np.linalg.norm(nxt - u) < 1e-9:
            return nxt
        u = nxt
    raise RuntimeError("geometric median did not converge")


class Risks:
    def __init__(self, points, weights):
        self.points, self.weights = points, weights
        self.last = None
        self.value = None

    def evaluate(self, u):
        key = tuple(np.asarray(u))
        if key == self.last:
            return self.value
        delta = u - self.points
        distances = np.sqrt(np.sum(delta * delta, axis=1) + 1e-20)
        gradient = delta / distances[:, None]
        mean = self.weights @ distances
        mean_grad = self.weights @ gradient
        order = np.argsort(-distances, kind="stable")
        w = self.weights[:, order]
        before = np.cumsum(w, axis=1) - w
        tail_weights = np.minimum(w, np.maximum(0.05 - before, 0)) / 0.05
        cvar = tail_weights @ distances[order]
        cvar_grad = tail_weights @ gradient[order]
        self.last, self.value = key, (mean, mean_grad, cvar, cvar_grad)
        return self.value


def solve_epigraph(risks, label, oracle, mode, initial):
    g = grid_point(label)
    base_mean, _, base_tail, _ = risks.evaluate(g)
    lo, hi = rectangle(label)
    differences = oracle if mode != "risk" else np.zeros_like(oracle)
    t0 = float(np.max(risks.evaluate(initial)[0] - differences))

    def constraints(x):
        mean, _, tail, _ = risks.evaluate(x[:2])
        values = [x[2] - mean + differences, np.array([(R * R - x[:2] @ x[:2]) / R])]
        if mode == "guarded":
            values += [base_mean - mean, base_tail - tail]
        return np.concatenate(values)

    def jacobian(x):
        _, mean_grad, _, tail_grad = risks.evaluate(x[:2])
        rows = [
            np.column_stack([-mean_grad, np.ones(len(oracle))]),
            np.array([[-2 * x[0] / R, -2 * x[1] / R, 0.0]]),
        ]
        if mode == "guarded":
            rows += [
                np.column_stack([-mean_grad, np.zeros(len(oracle))]),
                np.column_stack([-tail_grad, np.zeros(len(oracle))]),
            ]
        return np.vstack(rows)

    result = minimize(
        lambda x: x[2],
        [*initial, t0],
        jac=lambda x: np.array([0.0, 0.0, 1.0]),
        bounds=[(lo[0], hi[0]), (lo[1], hi[1]), (None, None)],
        constraints={"type": "ineq", "fun": constraints, "jac": jacobian},
        method="SLSQP",
        options={"maxiter": 400, "ftol": 1e-9},
    )
    residual = float(max(0.0, -constraints(result.x).min()))
    if not result.success or residual > 1e-5:
        raise RuntimeError(f"{label}/{mode}: {result.message}; residual={residual}")
    u = result.x[:2]
    if label % 5 == label // 5:
        u[:] = u.mean()
    if label // 5 == 2:
        u[1] = 0.0
    return u, {
        "success": bool(result.success),
        "iterations": int(result.nit),
        "objective_m": float(result.fun),
        "residual_m": residual,
        "minimum_mean_slack_m": float(np.min(base_mean - risks.evaluate(u)[0])),
        "minimum_tail_slack_m": float(np.min(base_tail - risks.evaluate(u)[2])),
    }


def build_table(resolution, checkpoint=None):
    started = time.perf_counter()
    points, joint = quadrature(*resolution)
    orbits, diagnostics = {}, {}
    for ix, iy in ORBITS:
        if time.perf_counter() - started > 1800:
            raise TimeoutError("table stage exceeded 1800 seconds; orbit checkpoints retained")
        label = (iy + 2) * 5 + ix + 2
        mass = joint[:, label].sum(axis=1)
        conditional = joint[:, label] / mass[:, None]
        valid = conditional.max(axis=0) > 0
        p, w = points[valid], conditional[:, valid]
        risks = Risks(p, w)
        g = grid_point(label)
        projected = project_disk(g)
        medians = np.asarray([geometric_median(p, row) for row in w])
        oracle = np.array([risks.evaluate(u)[0][i] for i, u in enumerate(medians)])
        nominal = medians[MODELS.index((14.0, 1.0))]
        pooled = geometric_median(p, (w * mass[:, None]).sum(axis=0))
        outputs = {
            "raw": np.zeros(2),
            "top1": g,
            "projected_top1": projected,
            "nominal_bayes": nominal,
            "pooled_bayes": pooled,
            "half_shrink": 0.5 * (projected + nominal),
        }
        diag = {"probabilities": mass.tolist(), "oracle_losses_m": oracle.tolist()}
        for method, mode in (
            ("ordinary_minimax_risk", "risk"),
            ("ordinary_minimax_regret", "regret"),
            ("guarded_regret", "guarded"),
        ):
            if ix == iy == 0:
                u, result = np.zeros(2), {"success": True, "iterations": 0, "symmetry_exact": True}
            else:
                u, result = solve_epigraph(risks, label, oracle, mode, projected)
            outputs[method], diag[method] = u, result
        key = f"{ix},{iy}"
        orbits[key] = {k: v.tolist() for k, v in outputs.items()}
        diag["risks"] = {
            m: {"mean": risks.evaluate(u)[0].tolist(), "cvar95": risks.evaluate(u)[2].tolist()}
            for m, u in outputs.items()
        }
        diagnostics[key] = diag
        if checkpoint:
            checkpoint(key, orbits[key], diag)
    table = {method: [] for method in METHODS}
    radii = []
    for label in range(25):
        x, y = label % 5 - 2, label // 5 - 2
        key = f"{max(abs(x), abs(y))},{min(abs(x), abs(y))}"
        for method in METHODS:
            u = np.array(orbits[key][method])
            if abs(x) < abs(y):
                u = u[::-1]
            u *= [1 if x >= 0 else -1, 1 if y >= 0 else -1]
            table[method].append(u.tolist())
        radii.append(support_radius(label, table["guarded_regret"][-1]))
    return {
        "resolution": list(resolution),
        "methods": list(METHODS),
        "offsets": table,
        "radii_m": radii,
        "diagnostics": diagnostics,
        "build_seconds": time.perf_counter() - started,
        "models": [list(m) for m in MODELS],
        "report_bound_m": R,
        "internal_bound_m": SMAX,
    }


def predict_public(public, table):
    if set(public) != {"reported_xy", "labels"}:
        raise ValueError("Only reported_xy and labels are accepted")
    reports = np.asarray(public["reported_xy"], float)
    labels = np.asarray(public["labels"])
    if reports.ndim != 2 or reports.shape[1] != 2 or labels.shape != (len(reports),):
        raise ValueError("invalid public shapes")
    if (
        labels.dtype.kind not in "iu"
        or np.any(labels < 0)
        or np.any(labels > 24)
        or not np.isfinite(reports).all()
    ):
        raise ValueError("invalid public values")
    return np.stack([reports + np.asarray(table["offsets"][m])[labels] for m in METHODS], axis=1)
