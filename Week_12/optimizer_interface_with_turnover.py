"""
Mean-variance portfolio optimizer with turnover control (pure Python, OSQP).

Extends Week_10/optimizer_interface.py. Solves

    max_w  alpha' w - (gamma/2) w' Sigma w - l2 * sum(w_i^2)
                    - kappa * sum |w_i - w0_i|

subject to

    Long-only:   sum(w) = 1,  0 <= w_i <= max_position
    Long-short:  sum(w) = 0,  -max_position <= w_i <= max_position,
                 sum |w_i| <= gross_leverage            (if gross_leverage > 0)
    Turnover:    sum |w_i - w0_i| <= max_turnover       (if max_turnover set)

w0 is the current (pre-trade) portfolio. kappa = turnover_penalty is a
linear cost per unit traded, in the units of alpha. Both the penalty and
max_turnover act on the L1 distance sum |w - w0| (buys + sells). The course
definition of turnover is TO = (1/2) sum |w - w0|, so a cap TO <= T is
max_turnover = 2 T here (momentum_backtest_with_turnover.py converts).

The absolute values are linearised with slack variables (see
Week_10/turnover_constraints_mvo.tex, Case 2):

    variables x = [w, g, t]
    g_i >= |w_i|          (gross leverage, long-short only)
    t_i >= |w_i - w0_i|   (turnover, when kappa > 0 or max_turnover set)

With kappa > 0 the linear objective term drives t_i to |w_i - w0_i|. With
kappa = 0 only the cap binds on t, which is all the cap needs.

If the turnover cap makes the problem infeasible (e.g. the budget is too
small to restore dollar neutrality after names leave the universe), a
phase-1 LP finds the smallest feasible turnover
    T_min = min sum|w - w0|  over the other constraints
and the problem is re-solved with the cap raised to T_min. The returned
status says so.

Note: l1_penalty keeps its Week_10 name but is a quadratic (L2)
concentration penalty l1_penalty * sum(w_i^2).

Requires: numpy, pandas, scipy, osqp.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import osqp

RELAX_TOL = 1e-6   # slack added to T_min when relaxing an infeasible cap


def _solve_qp(alpha, cov, risk_aversion, long_only, max_position,
              gross_leverage, l1_penalty, w0, turnover_penalty, max_turnover):
    n = len(alpha)
    use_gross = (not long_only) and gross_leverage > 0
    use_turn = turnover_penalty > 0 or max_turnover is not None

    # Variable blocks: w, then g (if use_gross), then t (if use_turn)
    nb = 1 + int(use_gross) + int(use_turn)
    N = nb * n
    iw = 0
    ig = n if use_gross else None
    it = (nb - 1) * n if use_turn else None

    def sel(start):
        """n x N selector of the block starting at column `start`."""
        return sp.csc_matrix((np.ones(n), (np.arange(n), start + np.arange(n))),
                             shape=(n, N))

    def row_sum(start):
        """1 x N row summing the block starting at column `start`."""
        return sp.csc_matrix((np.ones(n), (np.zeros(n, dtype=int), start + np.arange(n))),
                             shape=(1, N))

    # Objective 0.5 x'Px + q'x
    P_w = sp.csc_matrix(risk_aversion * cov + 2.0 * l1_penalty * np.eye(n))
    P = sp.block_diag([P_w] + [sp.csc_matrix((n, n))] * (nb - 1), format="csc")
    q = np.zeros(N)
    q[iw:iw + n] = -alpha
    if use_turn:
        q[it:it + n] = turnover_penalty

    Sw = sel(iw)
    rows, lo, hi = [], [], []

    # Budget
    b = 1.0 if long_only else 0.0
    rows.append(row_sum(iw)); lo.append([b]); hi.append([b])

    # Position bounds
    rows.append(Sw)
    lo.append(np.zeros(n) if long_only else -max_position * np.ones(n))
    hi.append(max_position * np.ones(n))

    if use_gross:
        Sg = sel(ig)
        rows += [Sg - Sw, Sg + Sw, row_sum(ig)]
        lo += [np.zeros(n), np.zeros(n), [-np.inf]]
        hi += [np.full(n, np.inf), np.full(n, np.inf), [gross_leverage]]

    if use_turn:
        St = sel(it)
        rows += [St - Sw, St + Sw]          # t - w >= -w0    t + w >= w0
        lo += [-w0, w0]
        hi += [np.full(n, np.inf), np.full(n, np.inf)]
        if max_turnover is not None:
            rows.append(row_sum(it))        # sum t <= max_turnover
            lo.append([-np.inf]); hi.append([max_turnover])

    A = sp.vstack(rows, format="csc")
    l = np.concatenate([np.asarray(v, dtype=float) for v in lo])
    u = np.concatenate([np.asarray(v, dtype=float) for v in hi])

    solver = osqp.OSQP()
    solver.setup(sp.triu(P, format="csc"), q, A, l, u,
                 verbose=False, alpha=1.6, eps_abs=1e-6, eps_rel=1e-6,
                 max_iter=20000, polish=True)
    res = solver.solve(raise_error=False)

    if res.info.status in ("solved", "solved inaccurate") and res.x is not None:
        return np.asarray(res.x[:n], dtype=float), 0
    return None, -1


def optimize_portfolio(alphas, cov_matrix, risk_aversion=1.0,
                       long_only=True, max_position=0.05,
                       gross_leverage=None, l1_penalty=0.0, min_positions=None,
                       w0=None, turnover_penalty=0.0, max_turnover=None):
    """
    Mean-variance portfolio optimizer with turnover control.

    Args:
        alphas: Expected returns (array, Series or one-column DataFrame)
        cov_matrix: Covariance matrix (n x n)
        risk_aversion: Risk aversion gamma (larger = more risk-averse)
        long_only: If True, w >= 0 and sum(w) = 1. Else sum(w) = 0
        max_position: Maximum absolute position size
        gross_leverage: Max sum of |w| (long-short only, default 2.0)
        l1_penalty: Quadratic concentration penalty l1_penalty * sum(w^2)
        min_positions: Not implemented
        w0: Current portfolio, aligned with alphas (default: zeros)
        turnover_penalty: kappa in  - kappa * sum|w - w0|  (alpha units)
        max_turnover: Aggregate cap  sum|w - w0| <= max_turnover  (None = off)

    Returns:
        weights: Portfolio weights (array)
        opt_value: Objective value (minimised form, includes turnover term)
        status: "optimal", "optimal (turnover cap relaxed to X)",
                "minimum-turnover portfolio (cap infeasible)" or "failed"
    """
    if isinstance(alphas, pd.DataFrame):
        alpha_array = pd.to_numeric(alphas.iloc[:, 0], errors='coerce').values
    elif isinstance(alphas, pd.Series):
        alpha_array = pd.to_numeric(alphas, errors='coerce').values
    else:
        alpha_array = np.array(alphas, dtype=float).flatten()
    alpha_array = np.where(np.isnan(alpha_array), 0.0, alpha_array).astype(float)
    n = len(alpha_array)

    cov_array = cov_matrix.values if isinstance(cov_matrix, pd.DataFrame) \
        else np.array(cov_matrix, dtype=float)

    if gross_leverage is None or (not long_only and gross_leverage < 0):
        gross_leverage = 2.0 if not long_only else -1.0

    w0 = np.zeros(n) if w0 is None else np.nan_to_num(np.asarray(w0, dtype=float))
    if w0.shape != (n,):
        raise ValueError(f"w0 has shape {w0.shape}, expected ({n},)")
    if max_turnover is not None and max_turnover < 0:
        raise ValueError("max_turnover must be >= 0")

    args = (alpha_array, cov_array, risk_aversion, long_only, max_position,
            gross_leverage, l1_penalty, w0, turnover_penalty)

    status = "optimal"
    weights, rc = _solve_qp(*args, max_turnover)
    if rc != 0 and max_turnover is not None:
        # Phase 1: smallest turnover any feasible portfolio needs (LP)
        w_min, rc1 = _solve_qp(np.zeros(n), np.zeros((n, n)), 0.0, long_only,
                               max_position, gross_leverage, 0.0, w0, 1.0, None)
        if rc1 == 0:
            cap = max(max_turnover, np.abs(w_min - w0).sum() * (1 + 1e-4) + RELAX_TOL)
            weights, rc = _solve_qp(*args, cap)
            if rc == 0:
                status = f"optimal (turnover cap relaxed to {cap:.4g})"
            else:
                weights, rc, status = w_min, 0, "minimum-turnover portfolio (cap infeasible)"
    if rc != 0:
        weights = np.full(n, 1.0 / n) if long_only else np.zeros(n)
        status = "failed"

    risk = 0.5 * risk_aversion * weights @ cov_array @ weights
    opt_value = risk - alpha_array @ weights
    if l1_penalty > 0:
        opt_value += l1_penalty * np.sum(weights ** 2)
    if turnover_penalty > 0:
        opt_value += turnover_penalty * np.abs(weights - w0).sum()

    return weights, opt_value, status


if __name__ == "__main__":
    # Self-test: turnover falls as kappa rises, and the cap binds.
    import time
    rng = np.random.default_rng(42)
    n = 100
    B = rng.standard_normal((n, 5)) * 0.1
    cov = B @ B.T + np.diag(rng.uniform(0.01, 0.04, n))
    kw = dict(risk_aversion=5.0, long_only=False, max_position=0.5,
              gross_leverage=5.0, l1_penalty=0.025)

    a0 = rng.standard_normal(n) * 0.05
    w0, _, _ = optimize_portfolio(a0, cov, **kw)
    a1 = 0.5 * a0 + rng.standard_normal(n) * 0.05     # new signal
    print(f"w0: gross {np.abs(w0).sum():.3f}  net {w0.sum():+.1e}")

    for kappa in [0.0, 0.001, 0.005, 0.02, 0.1]:
        t = time.time()
        w, _, st = optimize_portfolio(a1, cov, w0=w0, turnover_penalty=kappa, **kw)
        print(f"kappa {kappa:<6} turnover {np.abs(w - w0).sum():.4f}  "
              f"gross {np.abs(w).sum():.3f}  {st}  {1e3*(time.time()-t):.0f} ms")

    for cap in [None, 1.0, 0.5, 0.1, 0.0]:
        w, _, st = optimize_portfolio(a1, cov, w0=w0, max_turnover=cap, **kw)
        print(f"cap {str(cap):<5} turnover {np.abs(w - w0).sum():.4f}  "
              f"net {w.sum():+.1e}  gross {np.abs(w).sum():.3f}  {st}")

    # Infeasible cap: w0 not dollar neutral, so sum|w - w0| >= |sum w0|
    w0b = w0.copy(); w0b[0] += 0.3
    w, _, st = optimize_portfolio(a1, cov, w0=w0b, max_turnover=0.1, **kw)
    print(f"infeasible cap 0.1 (needs >= 0.3): turnover {np.abs(w - w0b).sum():.4f}  {st}")
