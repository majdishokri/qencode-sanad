# SPDX-License-Identifier: Apache-2.0
"""SANAD Quantum V1.3-Q: opt-in statevector VQE optimizer.

A single Pauli rotation has a sinusoidal objective; solve it analytically
(similar to Rotosolve). Otherwise use a metric Ishikawa predictor with an
Armijo fallback and a bounded inverse-BFGS metric. No reference energy or
Hamiltonian diagonalization is used by the optimization steps.
"""
from pathlib import Path
import json
import numpy as np

LABEL = "SANAD-V1.3-Q"


class BudgetExhausted(Exception):
    """The run has used its full objective/gradient invocation budget."""


class Oracle:
    """Count explicit objective and simulator-backprop gradient invocations."""

    def __init__(self, energy_fn, gradient_fn, limit):
        if limit < 1:
            raise ValueError("max_iter must be positive")
        self.energy_fn, self.gradient_fn, self.limit = energy_fn, gradient_fn, limit
        self.energy_calls = self.gradient_calls = 0
        self.best = (float("inf"), None)

    def _check(self):
        if self.energy_calls + self.gradient_calls >= self.limit:
            raise BudgetExhausted

    def energy(self, x):
        self._check()
        self.energy_calls += 1
        value = float(self.energy_fn(np.asarray(x, dtype=float)))
        if not np.isfinite(value):
            raise ValueError("nonfinite objective")
        if value < self.best[0]:
            self.best = value, np.array(x, dtype=float, copy=True)
        return value

    def gradient(self, x):
        self._check()
        self.gradient_calls += 1
        g = np.asarray(self.gradient_fn(x), dtype=float)
        if g.shape != np.asarray(x).shape or not np.all(np.isfinite(g)):
            raise ValueError("invalid gradient")
        return g


def single_rotation(circuit_fn, wires, n_params):
    """Only use the exact sinusoidal branch for one actual RX/RY rotation."""
    if n_params != 1 or len(wires) != 1:
        return False
    import pennylane as qml
    with qml.queuing.AnnotatedQueue() as queue:
        circuit_fn(np.zeros(1), wires=wires)
    ops = qml.tape.QuantumScript.from_queue(queue).operations
    return (len(ops) == 2 and ops[0].name == "BasisState"
            and ops[1].name in ("RY", "RX"))


def scalar_step(o, x0):
    """Exact fixed-point limit of the one-frequency model, independently evaluated."""
    t0 = float(x0[0])
    f0 = o.energy([t0])
    fp = o.energy([t0 + np.pi / 2])
    fm = o.energy([t0 - np.pi / 2])
    a = (fp + fm) / 2
    b, c = f0 - a, (fp - fm) / 2
    r = np.hypot(b, c)
    t = t0
    # Preserve the validated phase convention and wrap exactly once.
    if r >= 1e-14:
        t = t0 + (np.arctan2(c, b) + np.pi + np.pi) % (2 * np.pi) - np.pi
    e = o.energy([t])
    if abs(e - (a - r)) >= 1e-10:
        raise ValueError("single-rotation sinusoidal model inconsistent")


def metric_step(o, x0):
    """Bounded-metric Ishikawa predictor with a monotone Armijo safeguard."""
    x = np.array(x0, dtype=float, copy=True)
    n = x.size
    B = np.eye(n)
    f, g = o.energy(x), o.gradient(x)
    for _ in range(o.limit):
        if np.linalg.norm(g, np.inf) < 1e-9:
            break
        d = B @ g
        gd = float(g @ d)
        if gd <= 0 or not np.isfinite(gd):
            B, d = np.eye(n), g.copy()
            gd = float(g @ d)
        step = 1.
        y = x - .5 * step * d
        gy = o.gradient(y)
        z = x - step * (B @ gy)
        fz = o.energy(z)
        ok = fz <= f - 1e-4 * step * gd
        if not ok:
            while step >= 2**-24:
                z = x - step * d
                fz = o.energy(z)
                if fz <= f - 1e-4 * step * gd:
                    ok = True
                    break
                step *= .5
        if not ok:
            break
        gz = o.gradient(z)
        s, u = z - x, gz - g
        su = float(s @ u)
        if su > 1e-12 * np.linalg.norm(s) * np.linalg.norm(u) and su > 1e-20:
            rho = 1 / su
            V = np.eye(n) - rho * np.outer(s, u)
            B = V @ B @ V.T + rho * np.outer(s, s)
            B = (B + B.T) / 2
            lam = np.linalg.eigvalsh(B)
            if lam[0] < 1e-5 or lam[-1] > 1e5:
                ev, U = np.linalg.eigh(B)
                B = (U * np.clip(ev, 1e-5, 1e5)) @ U.T
        else:
            B = np.eye(n)
        x, f, g = z, fz, gz


def optimize(energy_fn, gradient_fn, x0, max_iter, *, scalar=False):
    """Return best actually measured trial, even when the budget is exhausted."""
    oracle = Oracle(energy_fn, gradient_fn, max_iter)
    try:
        (scalar_step if scalar else metric_step)(oracle, x0)
    except BudgetExhausted:
        pass
    return oracle.best[0], oracle.best[1], oracle.energy_calls, oracle.gradient_calls


def run_sanad(H_tapered, circuit_fn, n_params, max_iter, multistart, seed,
              backend, e_target, early_stop, checkpoint_path):
    """Use the upstream initialization, restart and certification-stop conventions.

    The reference is only used after a completed run to decide whether to
    start another restart. It is never passed to optimize().
    """
    import pennylane as qml
    import pennylane.numpy as pnp
    from qencode.pipeline.generate_entry_v4 import _utcnow

    if backend != "default.qubit":
        raise ValueError("SANAD requires default.qubit (simulator backprop)")
    if n_params < 1 or multistart < 1 or max_iter < 1:
        raise ValueError("SANAD requires positive parameters, max_iter and multistart")
    wires = sorted(H_tapered.wires)
    dev = qml.device(backend, wires=wires)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def energy_fn(params):
        circuit_fn(params, wires=wires)
        return qml.expval(H_tapered)

    grad = qml.grad(energy_fn)
    scalar = single_rotation(circuit_fn, wires, n_params)
    rng = np.random.default_rng(seed)
    best_energy, best_params = np.inf, None
    total_e = total_g = 0
    stopped = False
    for run in range(multistart):
        x0 = np.zeros(n_params) if run == 0 else rng.uniform(-np.pi, np.pi, n_params)
        e, p, ec, gc = optimize(energy_fn,
                               lambda x: grad(pnp.array(x, requires_grad=True)),
                               x0, max_iter, scalar=scalar)
        total_e += ec
        total_g += gc
        if e < best_energy:
            best_energy, best_params = e, p
        print(f"    SANAD run {run+1}/{multistart}: E={e:.10f} Ha "
              f"(objective={ec}, backprop gradients={gc})")
        if checkpoint_path is not None:
            try:
                Path(checkpoint_path).write_text(json.dumps({
                    "restart_completed": run+1, "total_restarts": multistart,
                    "best_energy_hartree": best_energy,
                    "best_params": best_params.tolist(),
                    "total_nfev": total_e+total_g,
                    "saved_utc": _utcnow(),
                }))
            except OSError as exc:
                print(f"    [WARN] Checkpoint write failed: {exc}")
        if early_stop and e_target is not None and abs(best_energy - e_target) < 0.01:
            stopped = True
            break
    if checkpoint_path is not None:
        try:
            Path(checkpoint_path).unlink(missing_ok=True)
        except OSError:
            pass
    return {
        "best_energy_hartree": float(best_energy),
        "optimal_params": best_params.tolist(),
        "num_params": n_params,
        "nfev": total_e + total_g,
        "optimizer": LABEL,
        "multistart_runs": run+1,
        "stopped_early": stopped,
        "computed_utc": _utcnow(),
        "objective_evaluations": total_e,
        "gradient_evaluations": total_g,
        "evaluation_unit": "simulator_oracle_invocation",
    }
