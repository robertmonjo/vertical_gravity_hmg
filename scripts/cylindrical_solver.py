from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


@dataclass
class CylGrid:
    R: np.ndarray
    z: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return (self.R.size, self.z.size)

    @property
    def dR(self) -> float:
        return float(self.R[1] - self.R[0])

    @property
    def dz(self) -> float:
        return float(self.z[1] - self.z[0])


def make_grid(r_min: float = 0.1, r_max: float = 40.0, z_max: float = 20.0, nR: int = 121, nz: int = 121) -> CylGrid:
    return CylGrid(R=np.linspace(r_min, r_max, nR), z=np.linspace(-z_max, z_max, nz))


def solve_axisymmetric(
    grid: CylGrid,
    rhs: np.ndarray,
    boundary: np.ndarray,
    mu: float = 0.0,
) -> np.ndarray:
    """Solve (laplacian - mu^2) phi = rhs on a uniform cylindrical grid.

    Boundary values are Dirichlet on the outer radial and vertical sides.
    If the grid includes R=0, regular axisymmetry is imposed on the inner
    radial side. The operator is dRR + (1/R)dR + dzz.
    """
    nR, nz = grid.shape
    dR2 = grid.dR * grid.dR
    dz2 = grid.dz * grid.dz
    n = nR * nz
    mat = lil_matrix((n, n), dtype=float)
    vec = rhs.reshape(n).astype(float).copy()

    def idx(i: int, j: int) -> int:
        return i * nz + j

    for i, R in enumerate(grid.R):
        for j, _z in enumerate(grid.z):
            row = idx(i, j)
            if i == nR - 1 or j == 0 or j == nz - 1 or (i == 0 and R > 0.0):
                mat[row, row] = 1.0
                vec[row] = boundary[i, j]
                continue

            if i == 0:
                # At the symmetry axis, dRR phi + (1/R) dR phi tends to
                # 2 dRR phi. With an even extension across R=0 this gives
                # 4 (phi[1] - phi[0]) / dR^2.
                mat[row, idx(i + 1, j)] = 4.0 / dR2
                mat[row, idx(i, j + 1)] = 1.0 / dz2
                mat[row, idx(i, j - 1)] = 1.0 / dz2
                mat[row, row] = -4.0 / dR2 - 2.0 / dz2 - mu * mu
                continue

            rp = 1.0 / dR2 + 1.0 / (2.0 * R * grid.dR)
            rm = 1.0 / dR2 - 1.0 / (2.0 * R * grid.dR)
            zp = 1.0 / dz2
            zm = 1.0 / dz2
            cc = -2.0 / dR2 - 2.0 / dz2 - mu * mu

            mat[row, idx(i + 1, j)] = rp
            mat[row, idx(i - 1, j)] = rm
            mat[row, idx(i, j + 1)] = zp
            mat[row, idx(i, j - 1)] = zm
            mat[row, row] = cc

    sol = spsolve(mat.tocsr(), vec)
    return sol.reshape((nR, nz))


def gradients(grid: CylGrid, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dR = np.gradient(phi, grid.dR, axis=0, edge_order=2)
    dz = np.gradient(phi, grid.dz, axis=1, edge_order=2)
    return dR, dz


def cylindrical_divergence(grid: CylGrid, FR: np.ndarray, Fz: np.ndarray) -> np.ndarray:
    R = grid.R[:, None]
    div_R = np.empty_like(FR, dtype=float)
    if grid.R[0] == 0.0:
        div_R[1:] = np.gradient(R * FR, grid.dR, axis=0, edge_order=2)[1:] / R[1:]
        # For a regular axisymmetric vector field FR = slope * R + O(R^3),
        # (1/R) d(R FR)/dR tends to 2 * slope at the axis.
        div_R[0] = 2.0 * (FR[1] - FR[0]) / grid.dR
    else:
        div_R[:] = np.gradient(R * FR, grid.dR, axis=0, edge_order=2) / R
    div_z = np.gradient(Fz, grid.dz, axis=1, edge_order=2)
    return div_R + div_z


def interp2(grid: CylGrid, values: np.ndarray, Rq: np.ndarray, zq: np.ndarray) -> np.ndarray:
    Rq = np.asarray(Rq, dtype=float)
    zq = np.asarray(zq, dtype=float)
    out = np.empty_like(Rq, dtype=float)
    for k, (R, z) in enumerate(zip(Rq, zq)):
        i = int(np.searchsorted(grid.R, R) - 1)
        j = int(np.searchsorted(grid.z, z) - 1)
        i = max(0, min(i, grid.R.size - 2))
        j = max(0, min(j, grid.z.size - 2))
        R0, R1 = grid.R[i], grid.R[i + 1]
        z0, z1 = grid.z[j], grid.z[j + 1]
        t = (R - R0) / (R1 - R0)
        u = (z - z0) / (z1 - z0)
        out[k] = (
            (1 - t) * (1 - u) * values[i, j]
            + t * (1 - u) * values[i + 1, j]
            + (1 - t) * u * values[i, j + 1]
            + t * u * values[i + 1, j + 1]
        )
    return out

