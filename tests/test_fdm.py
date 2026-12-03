import numpy as np
import pytest

from thermal_pinn.fdm import FDSolver


def _mms_error(n: int, m2: float = 10.0) -> float:
    """Manufactured solution that satisfies all four boundary conditions exactly."""
    s = FDSolver(n)
    X, Y = s.grid.mesh()
    exact = np.sin(0.5 * np.pi * X) * np.cos(np.pi * Y)
    f = (0.25 * np.pi**2 + np.pi**2 + m2) * exact
    num = s.solve_rhs(m2, f)
    return float(np.max(np.abs(num - exact)))


def test_mms_second_order_convergence():
    errs = [_mms_error(n) for n in (16, 32, 64)]
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert all(1.9 < p < 2.1 for p in orders), orders


@pytest.mark.parametrize("m2,x0,y0", [(1.0, 0.5, 0.5), (50.0, 0.3, 0.7), (100.0, 0.7, 0.25)])
def test_energy_balance_closes(m2, x0, y0):
    s = FDSolver(64)
    theta = s.solve(m2, x0, y0)
    eb = s.energy_balance(theta, m2, x0, y0)
    assert abs(eb["imbalance"]) < 1e-9 * eb["q_in"], eb


def test_mirror_symmetry_in_y():
    s = FDSolver(64)
    theta = s.solve(5.0, 0.4, 0.5)
    np.testing.assert_allclose(theta, theta[:, ::-1], atol=1e-12)


def test_dirichlet_edge_and_positivity():
    s = FDSolver(64)
    theta = s.solve(20.0, 0.5, 0.5)
    assert np.all(theta[0] == 0.0)
    assert theta.min() >= -1e-12  # maximum principle: positive source -> nonnegative field
