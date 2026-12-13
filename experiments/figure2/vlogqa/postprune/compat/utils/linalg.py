"""Upstream damped LSMR formulation, using SciPy rather than CuPy.

The system, damp=1, shift toward all-ones, and success stop codes match
utils/linalg.py at upstream commit 806ac5a6ff53b4978e5330d45a3de692493e4d0b.
CPU/SciPy and GPU/CuPy roundoff and runtime can differ.
"""
import torch
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import lsmr

SOLVER_AUDIT = []


@torch.no_grad()
def lsmr_cupy_solver(A, B):
    shifted = B - A.sum(dim=1)
    if B.shape[0] == 1:
        if A[0, 0].abs() < 1e-30:
            SOLVER_AUDIT.append({"variables": 1, "success": False, "reason": "zero denominator"})
            return torch.ones_like(B), False
        solution = shifted / A[0, 0] + 1
        SOLVER_AUDIT.append({"variables": 1, "success": True, "max_abs_scale": float(solution.abs().max())})
        return solution, True
    # Use double precision in the CPU solver to avoid SciPy float32 overflow in
    # condition-number diagnostics. The equations and damp value are unchanged.
    result = lsmr(A.detach().cpu().double().numpy(), shifted.detach().cpu().double().numpy(), damp=1)
    fitted = result[0]
    fallback = False
    if result[1] >= 3:
        # A is a symmetric normal-equation matrix assembled by upstream rescale.
        # Solve the SAME damped LSMR objective exactly, rather than aborting all
        # remaining layers when its default iteration cap is reached.
        matrix = A.detach().cpu().double().numpy()
        target = shifted.detach().cpu().double().numpy()
        if not np.allclose(matrix, matrix.T, rtol=1e-7, atol=1e-10):
            raise RuntimeError("Rescale matrix unexpectedly nonsymmetric")
        values, vectors = eigh((matrix + matrix.T) / 2, check_finite=True)
        fitted = vectors @ ((values / (values * values + 1.0)) * (vectors.T @ target))
        fallback = True
    solution = torch.as_tensor(fitted, device=A.device, dtype=A.dtype) + 1
    success = bool(torch.isfinite(solution).all()) and (result[1] < 3 or fallback)
    SOLVER_AUDIT.append({"variables": len(B), "success": success,
                         "stop_code": int(result[1]), "iterations": int(result[2]),
                         "same_objective_eigendecomposition_fallback": fallback,
                         "max_abs_scale": float(solution.abs().max())})
    return solution, success
