"""
mvo_walkforward.py

Walk-forward mean-variance backtest on predicted returns.

Adapted from Week_12/momentum_backtest_with_turnover.stage_all, with the
same covariance models, optimizer, turnover control, cost and return
accounting. The differences:

* alpha is a forecast in return units, alpha_i = E[r_i over the next h
  trading days], supplied per (permno, form_date). stage_all used the
  momentum decile minus 5.5.
* The daily covariance is scaled to the forecast horizon so both terms of
  the objective are h-day quantities:

      Sigma_h = h * Sigma_daily

      max_w  alpha' w - (gamma/2) w' Sigma_h w - l2 * sum w_i^2 - kappa * sum |w_i - w0_i|

* fixed_gross=True (default) makes every long-short book use exactly
  gross_leverage = sum |w|. The optimal unconstrained book scales with alpha
  (w ~ Sigma^-1 alpha / gamma), so with a cap alone the book shrinks when
  forecasts are small. When the cap does not bind, gamma and l2 are divided
  by the smallest s >= 1 for which it does: w(s) is the optimal book with
  risk aversion gamma/s, and sum |w(s)| = gross_leverage. Without turnover
  control or a binding max_position this is the same as w * G / sum|w|;
  otherwise s is found by bisection. The effective gamma/s is recorded.

* stratified=Q skips the optimizer and the covariance: on each rebalance
  the alphas are ranked into Q quantiles and the book is equal weight
  within the top quantile (long) and the bottom quantile (short), each leg
  gross_leverage/2. Long only: the top quantile alone, sum w = 1. Costs,
  holding and return accounting are unchanged; the turnover controls,
  risk aversion, l2 and max_position do not apply.

* Rebalance dates are any dates (every h trading days in the driver), not
  only month ends. Each book is held from the day after its form date
  through the next form date.

The output dictionary has the stage_all format, so the Week 12 reporter
(print_performance_summary, plot_performance) reads it unchanged. Because
the reporter's turnover columns assume one rebalance per month, use
monthly_turnover() below in place of mb.turnover_by_holding_month (the
driver does this).
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Week_12'))

import momentum_backtest_with_turnover as mb                 # noqa: E402
from optimizer_interface_with_turnover import optimize_portfolio  # noqa: E402


def run_walk_forward(alphas, conn, horizon, trade_end, cost_bps=0.0,
                     risk_aversion=5.0, long_only=False, l2_penalty=0.025,
                     max_position=2.0, gross_leverage=1.0, lookback_days=252,
                     n_factors=50, pca_cov=True, turnover_penalty=0.0,
                     max_turnover=None, turnover_first_period=False,
                     fixed_gross=True, stratified=None, verbose=False, print_every=50):
    """Walk-forward MVO.

    alphas: DataFrame with columns permno, form_date, alpha (forecast of
        the h-day return, in return units).
    horizon: h, the forecast horizon in trading days; the daily covariance
        is multiplied by h.
    stratified: None for MVO, or Q >= 2 for the stratified (top minus bottom
        quantile) book; see the module docstring.
    print_every: print a progress line every print_every rebalances
        (1: every rebalance). Each line shows the compounded return since the
        previous line. The first and last rebalances, skipped rebalances and
        non-optimal solves are always printed.
    Other arguments as in Week_12 stage_all.

    Returns {'summary': {...}, 'long_only': bool} in the stage_all format,
    plus summary['gross'] (sum |w| per form date).
    """
    alphas = alphas.dropna(subset=['alpha'])
    form_dates = sorted(pd.to_datetime(alphas['form_date'].unique()))
    all_permnos = alphas['permno'].unique()

    print("\n" + "=" * 80)
    print("WALK-FORWARD MVO CONFIGURATION")
    print("=" * 80)
    print(f"Stocks: {len(all_permnos)}   rebalances: {len(form_dates)}   "
          f"{form_dates[0].date()} to {form_dates[-1].date()}")
    if stratified:
        print(f"alpha: predicted {horizon}-day return   portfolio: stratified, "
              f"{stratified} quantiles, equal weight, "
              f"{'top quantile' if long_only else 'top minus bottom'}")
        print(f"gross leverage {1.0 if long_only else gross_leverage}   long only {long_only}   "
              f"cost {cost_bps} bps   (no optimizer, no turnover control)")
    else:
        print(f"alpha: predicted {horizon}-day return   covariance: "
              f"{f'two-stage PCA ({n_factors} factors)' if pca_cov else 'empirical'} daily x {horizon}, "
              f"lookback {lookback_days} calendar days")
        print(f"risk aversion {risk_aversion}   gross leverage {gross_leverage}   "
              f"max position {max_position}   l2 {l2_penalty}   long only {long_only}")
        print(f"gross: {'fixed at' if fixed_gross and not long_only else 'capped at'} {gross_leverage}")
        print(f"turnover penalty {turnover_penalty}   max turnover "
              f"{max_turnover if max_turnover is not None else 'none'}   cost {cost_bps} bps")
    print("=" * 80)

    start = form_dates[0] - pd.Timedelta(days=lookback_days + 30)
    crsp = mb.download_crsp_returns(conn, all_permnos, start, pd.Timestamp(trade_end))
    for c in ['ret', 'exret', 'mkt', 'rf']:
        crsp[c] = crsp[c].astype(float)
    ret_wide = crsp.pivot_table(index='date', columns='permno', values='ret', aggfunc='first')
    mkt = crsp.groupby('date')['mkt'].first()
    rf = crsp.groupby('date')['rf'].first().fillna(0.0)

    s = {'weights': {}, 'permnos': {}, 'turnover': {}, 'gross': {}, 'gamma_eff': {},
         'dates': [], 'daily_returns': [], 'benchmark_returns': [],
         'rf_returns': [], 'daily_turnover': [], 'n_names': []}
    prev_w = {}
    drifted_w = None
    since_days, since_growth = 0, 1.0           # since the last progress line

    for i, fd in enumerate(form_dates):
        fd_str = fd.strftime('%Y-%m-%d')
        head = f"[{i+1}/{len(form_dates)}] {fd_str}"
        a = alphas[alphas['form_date'] == fd]
        if len(a) < 10:
            print(f"{head} SKIP ({len(a)} stocks)")
            continue
        permnos = a['permno'].values
        alpha = a['alpha'].values.astype(float)

        # No signal (alpha constant across stocks, e.g. a penalized fit with
        # every coefficient zero): keep the current book and trade nothing.
        # The first book has nothing to hold and stays flat.
        hold = bool(prev_w) and np.std(alpha) < FLAT_ALPHA_SD
        if hold:
            permnos = np.array(list(prev_w))
            w = np.array([prev_w[p] for p in permnos])
            gross = np.abs(w).sum()
            status, scale = 'hold', np.nan
        elif stratified:
            w = stratified_weights(alpha, stratified, gross_leverage, long_only)
            gross = np.abs(w).sum()
            status, scale = 'stratified', np.nan
        else:
            if pca_cov:
                cov, _ = mb.compute_pca_covariance_matrix(
                    crsp, permnos, fd, n_factors=n_factors, lookback_days=lookback_days,
                    two_stage=True, include_idiosyncratic=True, verbose=verbose)
            else:
                cov, _ = mb.compute_empirical_covariance_matrix(
                    crsp, permnos, fd, lookback_days=lookback_days, verbose=verbose)
            if cov is None:
                print(f"{head} SKIP (no covariance)")
                continue
            cov = horizon * np.nan_to_num(cov)

            # Turnover control against the current book (Week 12 logic)
            w0 = np.array([prev_w.get(p, 0.0) for p in permnos])
            forced = sum(abs(v) for p, v in prev_w.items() if p not in set(permnos))
            control = bool(prev_w) or turnover_first_period
            cap = (max(2.0 * max_turnover - forced, 0.0)
                   if control and max_turnover is not None else None)
            kappa = turnover_penalty if control else 0.0

            def solve(scale):
                w, _, status = optimize_portfolio(
                    alpha, cov, risk_aversion=risk_aversion / scale, long_only=long_only,
                    max_position=max_position, l1_penalty=l2_penalty / scale,
                    gross_leverage=gross_leverage, w0=w0,
                    turnover_penalty=kappa, max_turnover=cap)
                return np.asarray(w, dtype=float), status

            w, status = solve(1.0)
            scale = 1.0
            if fixed_gross and not long_only:
                w, scale, status = _fill_gross(w, status, solve, gross_leverage, max_position,
                                               exact_rescale=(kappa == 0 and cap is None))
            gross = np.abs(w).sum()
            if gross < FLAT_GROSS:                   # no signal: optimizer residue only
                w, gross = np.zeros_like(w), 0.0
        s['gamma_eff'][fd_str] = risk_aversion / scale
        n_names = mb.names_held(w)

        new_w = dict(zip(permnos, w))
        traded = sum(abs(new_w.get(p, 0.0) - prev_w.get(p, 0.0))
                     for p in set(new_w) | set(prev_w))
        cost = cost_bps / 1e4 * traded
        # Turnover as a fraction of the new book; into a flat book, of the
        # old one (selling everything is 100%, not traded / 0)
        denom = gross if gross > 0 else sum(abs(v) for v in prev_w.values())
        s['weights'][fd_str] = w
        s['permnos'][fd_str] = permnos
        s['turnover'][fd_str] = 0.5 * traded
        s['gross'][fd_str] = gross
        prev_w = new_w

        # Hold through the next form date (last book: through trade_end)
        hold_end = form_dates[i + 1] if i + 1 < len(form_dates) else pd.Timestamp(trade_end)
        days = ret_wide.index[(ret_wide.index > fd) & (ret_wide.index <= hold_end)]
        R = ret_wide.reindex(index=days, columns=permnos).to_numpy()

        if drifted_w is None:
            day_to = np.nan
        else:
            day_to = 0.5 * sum(abs(new_w.get(p, 0.0) - drifted_w.get(p, 0.0))
                               for p in set(new_w) | set(drifted_w))
            day_to = day_to / denom if denom > 0 else 0.0

        period = []
        for k, d in enumerate(days):
            r = np.nan_to_num(R[k])                  # missing return counts as 0
            pr = float(w @ r) - (cost if k == 0 else 0.0)
            period.append(pr)
            s['dates'].append(d.strftime('%Y-%m-%d'))
            s['daily_returns'].append(pr)
            s['daily_turnover'].append(day_to)
            s['n_names'].append(n_names)
            if long_only:
                s['benchmark_returns'].append(float(mkt.get(d, 0.0)))
                s['rf_returns'].append(float(rf.get(d, 0.0)))
            else:                                    # self-financing: already excess
                s['benchmark_returns'].append(0.0)
                s['rf_returns'].append(0.0)
            # Book drifts over the day and is traded back to w at the close
            w_tilde = w * (1 + r) / (1 + w @ r)
            day_to = 0.5 * np.abs(w - w_tilde).sum() / gross if gross > 0 else 0.0
            drifted_w = dict(zip(permnos, w_tilde))

        corr = (pearsonr(w, alpha)[0] if not hold and np.std(w) > 0 and np.std(alpha) > 0
                else np.nan)
        since_days += len(days)
        since_growth *= np.prod(1 + np.array(period))
        if (print_every <= 1 or i % print_every == 0 or i == len(form_dates) - 1
                or status not in ('optimal', 'hold', 'stratified')):
            print(f"{head}{'' if status in ('optimal', 'stratified') else f' [{status}]'}  "
                  f"{since_days}d ret {since_growth - 1:+.4f}  gross {gross:.2f}  "
                  f"long {w[w > 0].sum():.2f}  names {n_names}  "
                  f"max|w| {np.abs(w).max():.3f}  "
                  f"TO {0.5 * traded:.3f}  corr(w,alpha) {corr:+.2f}  "
                  f"gamma_eff {risk_aversion / scale:.3g}", flush=True)
            since_days, since_growth = 0, 1.0

    print("=" * 80)
    summary = {k: s[k] for k in ['weights', 'permnos', 'daily_returns', 'benchmark_returns',
                                 'rf_returns', 'dates', 'turnover', 'gross', 'gamma_eff']}
    summary['returns_ts'] = pd.DataFrame({
        'date': s['dates'], 'return': s['daily_returns'],
        'benchmark': s['benchmark_returns'], 'rf': s['rf_returns'],
        'daily_turnover': s['daily_turnover'], 'n_names': s['n_names']})
    return {'summary': summary, 'long_only': long_only}


def stratified_weights(alpha, n_quantiles, gross_leverage=1.0, long_only=False):
    """Equal-weight quantile book. Ranks alpha into n_quantiles groups (ties
    broken by order); long the top group, short the bottom group, each leg
    gross_leverage/2. Long only: the top group, sum w = 1. Constant alpha
    (no signal) gives a flat book."""
    alpha = np.asarray(alpha, dtype=float)
    w = np.zeros(len(alpha))
    if np.std(alpha) < FLAT_ALPHA_SD:
        return w
    q = pd.qcut(pd.Series(alpha).rank(method='first'), n_quantiles,
                labels=False).to_numpy()
    top, bot = q == n_quantiles - 1, q == 0
    if long_only:
        w[top] = 1.0 / top.sum()
    else:
        w[top] = 0.5 * gross_leverage / top.sum()
        w[bot] = -0.5 * gross_leverage / bot.sum()
    return w


FLAT_GROSS = 1e-8     # a book with sum|w| below this is treated as flat (w = 0)
FLAT_ALPHA_SD = 1e-8  # alpha spread below this: no signal, the book is held


def _fill_gross(w, status, solve, G, max_position, exact_rescale, tol=1e-3):
    """Return (w, s, status) with sum|w| = G, where w is the optimal book
    at risk aversion gamma/s (and l2/s), s >= 1 the smallest such scale."""
    g = np.abs(w).sum()
    if g >= G * (1 - tol) or g <= 1e-12:
        return w, 1.0, status
    s = G / g
    if exact_rescale and np.abs(w).max() * s <= max_position:
        return w * s, s, status          # no binding constraint: w(s) = s * w(1)
    lo, hi = 1.0, s                      # gross(lo) < G; grow hi until gross(hi) ~ G
    w_hi, st_hi = solve(hi)
    while np.abs(w_hi).sum() < G * (1 - tol) and hi < 1e8:
        lo, hi = hi, hi * 4
        w_hi, st_hi = solve(hi)
    for _ in range(40):
        if hi / lo < 1 + tol:
            break
        mid = np.sqrt(lo * hi)
        w_mid, st_mid = solve(mid)
        if np.abs(w_mid).sum() >= G * (1 - tol):
            hi, w_hi, st_hi = mid, w_mid, st_mid
        else:
            lo = mid
    return w_hi, hi, st_hi


def monthly_turnover(data):
    """{holding month: turnover} for the Week 12 reporter when there are
    several rebalances per month.

    Each rebalance's turnover, as a fraction of its gross book (of the
    previous book when the new one is flat), is added to
    the month in which its holding period starts (the month after the form
    date's day). The first rebalance builds the book and is excluded. The
    reporter then shows the average and maximum monthly turnover and 12 x
    the average as annual turnover, which is correct for any rebalance
    frequency.
    """
    out = {}
    prev_gross = 0.0
    for k, fd in enumerate(sorted(data.get('turnover', {}))):
        if k == 0:
            prev_gross = data['gross'][fd]
            continue
        denom = data['gross'][fd] if data['gross'][fd] > 0 else prev_gross
        prev_gross = data['gross'][fd]
        f = data['turnover'][fd] / denom if denom > 0 else 0.0
        if np.isfinite(f):
            m = (pd.Timestamp(fd) + pd.Timedelta(days=1)).to_period('M')
            out[m] = out.get(m, 0.0) + f
    return out
