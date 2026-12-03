"""Second-order finite-difference reference solver.

Vertex-centred grid with N intervals per side (h = 1/N). Dirichlet nodes on
x = 0 are eliminated; Neumann edges use the mirror ghost-node closure, which
is second-order and conservative with trapezoidal quadrature weights.

This solver is the ground truth for every metric in the project, so it is
verified independently (tests/test_fdm.py, scripts/verify_solver.py):
  * method of manufactured solutions -> observed order ~2
  * discrete energy balance          -> closes to round-off
  * mirror symmetry in y             -> exact
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .problem import source_np


def _second_diff_1d(n_int: int, h: float, left: str, right: str) -> sp.csr_matrix:
    """1D matrix for -d2/dx2 on nodes, given BC types ('dirichlet'|'neumann').

    For a Dirichlet end the boundary node is removed from the unknowns.
    For a Neumann end the ghost node is mirrored (u_{-1} = u_{1}).
    """
    nodes = np.arange(n_int + 1)
    if left == "dirichlet":
        nodes = nodes[1:]
    if right == "dirichlet":
        nodes = nodes[:-1]
    m = len(nodes)
    main = np.full(m, 2.0)
    lower = np.full(m - 1, -1.0)
    upper = np.full(m - 1, -1.0)
    A = sp.diags([lower, main, upper], [-1, 0, 1], format="lil")
    if left == "neumann":
        A[0, 1] = -2.0
    if right == "neumann":
        A[m - 1, m - 2] = -2.0
    return (A / h**2).tocsr()


@dataclass
class Grid:
    n: int

    @property
    def h(self) -> float:
        return 1.0 / self.n

    @property
    def x(self) -> np.ndarray:
        return np.linspace(0.0, 1.0, self.n + 1)

    def mesh(self):
        """Full (n+1, n+1) meshgrid, indexing='ij' -> X[i, j] = x_i."""
        return np.meshgrid(self.x, self.x, indexing="ij")

    def trapz_weights(self) -> np.ndarray:
        w1 = np.full(self.n + 1, self.h)
        w1[[0, -1]] *= 0.5
        return np.outer(w1, w1)


class FDSolver:
    """Solve  -lap(theta) + m2*theta = f  with theta=0 on x=0, Neumann elsewhere."""

    def __init__(self, n: int = 128):
        self.grid = Grid(n)
        h = self.grid.h
        self._Dx = _second_diff_1d(n, h, "dirichlet", "neumann")  # n unknowns in x
        self._Dy = _second_diff_1d(n, h, "neumann", "neumann")  # n+1 unknowns in y
        self.nx, self.ny = self._Dx.shape[0], self._Dy.shape[0]
        # unknown ordering: index = i * ny + j, with i over x-nodes 1..n
        self._L = sp.kron(self._Dx, sp.identity(self.ny)) + sp.kron(
            sp.identity(self.nx), self._Dy
        )
        self._I = sp.identity(self.nx * self.ny, format="csr")

    def solve_rhs(self, m2: float, f: np.ndarray, g_left: np.ndarray | None = None) -> np.ndarray:
        """General solve. f is (n+1, n+1) on the full grid; g_left optional Dirichlet data."""
        n, h = self.grid.n, self.grid.h
        rhs = f[1:, :].copy()
        if g_left is not None:
            rhs[0, :] += g_left / h**2
        A = (self._L + m2 * self._I).tocsc()
        u = spla.spsolve(A, rhs.ravel())
        theta = np.zeros((n + 1, n + 1))
        theta[1:, :] = u.reshape(self.nx, self.ny)
        if g_left is not None:
            theta[0, :] = g_left
        return theta

    def solve(self, m2: float, x0: float, y0: float) -> np.ndarray:
        X, Y = self.grid.mesh()
        return self.solve_rhs(m2, source_np(X, Y, x0, y0))

    def energy_balance(self, theta: np.ndarray, m2: float, x0: float, y0: float) -> dict:
        """Heat in (source) vs heat out (face convection + cold edge).

        The cold-edge flux is recovered from the discrete equation at the
        x = 0 boundary half-cell, which makes the balance exact for this scheme.
        """
        g = self.grid
        X, Y = g.mesh()
        w = g.trapz_weights()
        q = source_np(X, Y, x0, y0)
        q_in = float(np.sum(w * q))
        q_conv = float(np.sum(w * m2 * theta))
        # Residual of the conservation law on the Dirichlet column gives the wall flux
        h = g.h
        lap_y = np.zeros(g.n + 1)
        t0 = theta[0]
        lap_y[1:-1] = (t0[2:] - 2 * t0[1:-1] + t0[:-2]) / h**2
        flux_x = (theta[1] - theta[0]) / h  # one-sided, corrected below
        # half-cell balance: (h/2)*(q - m2*theta + lap_y) + flux_x = wall flux
        wall = flux_x + 0.5 * h * (q[0] - m2 * t0 + lap_y)
        wy = np.full(g.n + 1, h)
        wy[[0, -1]] *= 0.5
        q_wall = float(np.sum(wy * wall))
        return {"q_in": q_in, "q_conv": q_conv, "q_wall": q_wall,
                "imbalance": q_in - q_conv - q_wall}
