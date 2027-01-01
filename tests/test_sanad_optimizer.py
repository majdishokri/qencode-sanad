"""Reference-free optimizer and optional upstream integration regression tests."""
import numpy as np
import pytest
from qencode.optimizers.sanad import optimize, single_rotation, run_sanad


@pytest.mark.parametrize("phase", [0.0, 0.7, 2.2, -1.3])
def test_scalar_exact_and_counted(phase):
    objective = lambda x: 2.0 + np.cos(x[0] + phase)
    def unused(_):
        pytest.fail("scalar path must not call a gradient")
    f, p, ne, ng = optimize(objective, unused, np.zeros(1), 4, scalar=True)
    assert f == pytest.approx(1.0, abs=1e-14)
    assert objective(p) == pytest.approx(f, abs=1e-14)
    assert (ne, ng) == (4, 0)


@pytest.mark.parametrize("budget", [1, 2, 3, 4, 5, 10])
def test_budget_and_measured_params(budget):
    f = lambda x: float(np.dot(x-1,x-1))
    g = lambda x: 2*(x-1)
    value, params, ne, ng = optimize(f, g, np.zeros(3), budget)
    assert ne + ng <= budget
    assert value == pytest.approx(f(params))
    assert value <= 3


def test_metric_quadratic():
    A = np.diag([1., 3., 10.])
    target = np.array([1., -2., 3.])
    f = lambda x: .5 * ((x-target) @ A @ (x-target))
    g = lambda x: A @ (x-target)
    value, p, ne, ng = optimize(f, g, np.zeros(3), 500)
    assert value < 1e-12
    assert np.linalg.norm(p-target) < 1e-5
    assert ne > 0 and ng > 0 and ne+ng <= 500


def test_reproducible_qnode_and_restart():
    import pennylane as qml
    H = qml.Z(0) + .4*qml.X(0)
    def circ(x, wires):
        qml.BasisState(np.array([0]), wires=wires)
        qml.RY(x[0], wires=wires[0])
    assert single_rotation(circ, [0], 1)
    a = run_sanad(H,circ,1,4,2,42,"default.qubit",None,False,None)
    b = run_sanad(H,circ,1,4,2,42,"default.qubit",None,False,None)
    for d in (a,b):
        assert d["best_energy_hartree"] == pytest.approx(-np.sqrt(1.16))
        assert d["nfev"] == 8
        assert d["gradient_evaluations"] == 0
        assert d["objective_evaluations"] == 8
    assert a["optimal_params"] == b["optimal_params"]
    with pytest.raises(ValueError, match="default.qubit"):
        run_sanad(H,circ,1,4,1,42,"lightning.qubit",None,False,None)


def test_unknown_robustness():
    from qencode import scoring
    assert scoring._optimiser_family("SANAD-V1.3-Q") == "hybrid"
    assert scoring._amplifies("SANAD-V1.3-Q", "uccsd") is None
