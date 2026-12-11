"""Open-source replacement for MOSEK in certifiable_uda_loc (replication helper).

The paper's code calls cert_tools.solve_sdp_mosek (MOSEK Optimizer API, commercial
license). This module provides a drop-in function with the same signature/outputs
that solves the *same* dual SDP

    max  b^T y   s.t.  H = Q_adj - sum_i y_i A_i  >= 0

with CVXPY + Clarabel (interior point, open source; SCS as an option), returning
X (primal moment matrix = dual of the LMI), H (certificate matrix), y, cost.

Call `install()` before running any of the upstream code paths. It rebinds the
name `solve_sdp_mosek` in cert_tools and in certifiable_uda_loc.utias_framework,
so problems built with solver="mosek" are silently solved by the open solver.
Nothing upstream is edited. The mosek package is imported by cert_tools but no
license is installed, so any accidental MOSEK solve would fail loudly.
"""
import os
import time

SOLVER = os.environ.get("DEMO_SOLVER", "clarabel").lower()
STATS = []  # per-solve diagnostics
VERBOSE = os.environ.get("DEMO_VERBOSE", "0") == "1"


def _clarabel_opts(verbose):
    tol = float(os.environ.get("DEMO_CLARABEL_TOL", "1e-9"))
    return dict(
        verbose=verbose,
        max_iter=500,
        tol_gap_abs=tol,
        tol_gap_rel=tol,
        tol_feas=tol,
        tol_ktratio=1e-8,
    )


def solve_sdp_open(Q, Constraints, primal=False, adjust=True, verbose=False,
                   options=None, tol=None, **kwargs):
    import cvxpy as cp
    import numpy as np
    import scipy.sparse as sp
    from cert_tools.sdp_solvers import adjust_Q

    Q_here, scale, offset = adjust_Q(Q) if adjust else (Q, 1.0, 0.0)
    Q_here = sp.csc_matrix(Q_here)
    n = Q_here.shape[0]
    As = [sp.csc_matrix(A) for A, _ in Constraints]
    b = np.array([float(bi) for _, bi in Constraints])
    m = len(As)

    y = cp.Variable(m)
    # H(y) = Q - sum y_i A_i  (affine, built as one sparse linear map)
    vecA = sp.hstack([A.reshape((n * n, 1), order="F") for A in As]).tocsc()
    Hvec = Q_here.reshape((n * n, 1), order="F").toarray().ravel() - vecA @ y
    H_expr = cp.reshape(Hvec, (n, n), order="F")
    lmi = (H_expr + H_expr.T) / 2 >> 0
    prob = cp.Problem(cp.Maximize(b @ y), [lmi])

    t0 = time.time()
    msg = "Optimal"
    try:
        if SOLVER == "scs":
            prob.solve(solver=cp.SCS, verbose=VERBOSE, eps=1e-9, max_iters=200000)
        else:
            prob.solve(solver=cp.CLARABEL, **_clarabel_opts(VERBOSE))
    except cp.SolverError as e:
        msg = f"solver error: {e}"
    dt = time.time() - t0
    status = prob.status
    STATS.append(dict(n=n, m=m, status=status, time=dt, solver=SOLVER))
    print(f"[open_sdp] {SOLVER}: n={n} m={m} status={status} time={dt:.2f}s",
          flush=True)

    if status not in ("optimal", "optimal_inaccurate") or y.value is None:
        return np.nan, {"H": None, "yvals": None, "cost": np.nan, "dual_cost": np.nan,
                        "msg": f"Other solution status: {status} {msg}"}
    if status == "optimal_inaccurate":
        msg = "Optimal (inaccurate)"

    X = np.array(lmi.dual_value)
    X = (X + X.T) / 2
    yvals = np.array(y.value)
    H = Q_here.toarray() - sum(yvals[i] * As[i].toarray() for i in range(m))
    dual_cost = prob.value * scale + offset  # b^T y (dual objective)
    cost = float(np.sum(Q_here.multiply(X))) * scale + offset  # <Q, X> (primal objective)
    return X, {"H": H, "yvals": yvals, "cost": cost, "dual_cost": dual_cost,
               "msg": msg}


class _PostImportPatcher:
    """sys.meta_path finder: after cert_tools.sdp_solvers executes, replace its
    solve_sdp_mosek. Activated at interpreter start-up by osrr_open_sdp.pth when
    OSRR_OPEN_SDP=1, so it also applies inside joblib/loky worker processes."""

    TARGET = "cert_tools.sdp_solvers"

    def find_spec(self, name, path=None, target=None):
        if name != self.TARGET:
            return None
        import importlib.machinery as im
        spec = im.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            module.solve_sdp_mosek = solve_sdp_open
            module._osrr_patched = True

        spec.loader.exec_module = exec_module
        return spec


def register_hook():
    import sys
    if not any(isinstance(f, _PostImportPatcher) for f in sys.meta_path):
        sys.meta_path.insert(0, _PostImportPatcher())


def install():
    import cert_tools
    import cert_tools.sdp_solvers as sdps
    import certifiable_uda_loc.utias_framework as uf

    cert_tools.solve_sdp_mosek = solve_sdp_open
    sdps.solve_sdp_mosek = solve_sdp_open
    uf.solve_sdp_mosek = solve_sdp_open
    print(f"[open_sdp] MOSEK calls routed to open solver: {SOLVER}", flush=True)
