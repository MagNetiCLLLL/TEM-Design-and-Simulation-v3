"""Reuse the symbolic factorization for successive 3-D FEM Newton matrices."""

import ctypes as ct
from ctypes.util import find_library
import os
from pathlib import Path
import sys
import numpy as np
import psutil
from scipy.sparse import triu


class SymmetricSolve:
    def __init__(self, reuse_factor=False):
        library = Path(sys.base_prefix) / "Library/bin/mkl_rt.2.dll"
        if not library.is_file():
            found = find_library("mkl_rt.2")
            if not found:
                raise OSError("MKL runtime is unavailable")
            library = Path(found).resolve()
        directory = library.parent
        self.search = os.add_dll_directory(str(directory))
        self.dll = ct.CDLL(str(library))
        self.dll.MKL_Set_Num_Threads.argtypes = [ct.c_int]
        # PARDISO's internal partition count must agree with the OpenMP team.
        # Requesting more workers than OMP_THREAD_LIMIT permits can fail or
        # stall in symbolic analysis even with a positive definite matrix.
        allocated = len(psutil.Process().cpu_affinity())
        omp_limit = int(
            os.environ.get("OMP_THREAD_LIMIT", str(allocated)).split(",")[0]
        )
        self.threads = max(1, min(allocated, omp_limit))
        self.dll.MKL_Set_Num_Threads(self.threads)
        self.handle = (ct.c_void_p * 64)()
        self.opts = (ct.c_int * 64)()
        self.kind = ct.c_int(2)
        self.dll.pardisoinit(self.handle, ct.byref(self.kind), self.opts)
        self.opts[34] = 1
        self.first = True
        self.reuse_factor = reuse_factor
        self.factored_upper = None

    def _call(self, phase, matrix, rhs, sol):
        ip = lambda x: ct.byref(ct.c_int(x))
        addr = lambda a: ct.c_void_p(a.ctypes.data)
        error = ct.c_int(0)
        self.dll.pardiso(
            self.handle,
            ip(1),
            ip(1),
            ct.byref(self.kind),
            ip(phase),
            ip(matrix.shape[0]),
            addr(matrix.data),
            addr(matrix.indptr),
            addr(matrix.indices),
            ct.c_void_p(),
            ip(1),
            self.opts,
            ip(0),
            addr(rhs),
            addr(sol),
            ct.byref(error),
        )
        if error.value:
            raise RuntimeError(f"Sparse factorization phase {phase}: {error.value}")

    def solve(self, matrix, rhs, *, relative_tolerance=1e-7):
        rhs = np.ascontiguousarray(rhs, dtype=float)
        self.last_linear_method = "direct"
        if not 0 < relative_tolerance < 1:
            raise ValueError(
                "The linear forcing tolerance must lie between zero and one"
            )
        if self.factored_upper is not None:
            from scipy.sparse.linalg import LinearOperator, cg

            def previous_inverse(vector):
                vector = np.ascontiguousarray(vector, dtype=float)
                output = np.empty_like(vector)
                self._call(33, self.factored_upper, vector, output)
                return output

            preconditioner = LinearOperator(
                matrix.shape, matvec=previous_inverse, dtype=float
            )
            iterations = []
            try:
                candidate, status = cg(
                    matrix,
                    rhs,
                    M=preconditioner,
                    rtol=0.5 * relative_tolerance,
                    atol=0,
                    maxiter=12,
                    callback=lambda unused: iterations.append(None),
                )
                error = np.linalg.norm(matrix @ candidate - rhs) / np.linalg.norm(rhs)
            except (RuntimeError, FloatingPointError):
                status, error = 1, np.inf
            if (
                status >= 0
                and np.isfinite(error)
                and error <= relative_tolerance
                and float(np.dot(candidate, rhs)) > 0.0
            ):
                print(
                    "Reused previous Newton factor",
                    len(iterations),
                    "PCG iterations, linear residual",
                    error,
                    flush=True,
                )
                self.last_linear_method = "previous_factor_pcg"
                self.last_linear_residual = float(error)
                return candidate
            print(
                "Refreshing numerical factor after PCG",
                len(iterations),
                "linear residual",
                error,
                flush=True,
            )
            self.factored_upper = None
        upper = triu(matrix, format="csr")
        upper.sort_indices()
        if upper.indptr.dtype != np.int32 or upper.indices.dtype != np.int32:
            raise ValueError("Expected 32-bit CSR indices")
        sol = np.zeros_like(rhs)
        if self.first:
            self._call(11, upper, rhs, sol)
            self.first = False
        self._call(22, upper, rhs, sol)
        self._call(33, upper, rhs, sol)
        error = np.linalg.norm(matrix @ sol - rhs) / np.linalg.norm(rhs)
        if not np.isfinite(error) or error > 1e-6:
            raise ValueError(f"Newton linear residual {error:g}")
        self.last_linear_residual = float(error)
        if self.reuse_factor:
            self.factored_upper = upper
        return sol

    def solve_fixed(self, matrix, rhs):
        """Solve another RHS with the same exact linear matrix and factor."""
        if self.factored_upper is None:
            return self.solve(matrix, rhs)
        rhs = np.ascontiguousarray(rhs, dtype=float)
        solution = np.empty_like(rhs)
        self._call(33, self.factored_upper, rhs, solution)
        error = np.linalg.norm(matrix @ solution - rhs) / np.linalg.norm(rhs)
        if not np.isfinite(error) or error > 1e-7:
            raise ValueError(f"Fixed-matrix linear residual {error:g}")
        return solution

    def release(self, matrix):
        """Release the native factors before loading a mesh for field extraction."""
        if not self.first:
            unused = np.zeros(1)
            self._call(-1, matrix, unused, unused)
            self.first = True
            self.factored_upper = None
