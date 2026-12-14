"""
signal_pruning.py

Signal pruning for signal_mvo_backtest.py: statistics and engines.

Every selection is made inside the walk-forward, from the training window
of the form date only (signal_engines.training_window). Each engine has the
signal_engines signature and is registered in signal_engines.ENGINES, so it
runs in the MVO backtest with  --engine NAME.

    1. economic pruning       add_momentum_segments, ECONOMIC_DROP
    2. IC screening           daily_ic, nw_tstat, ic_summary, select_by_ic
                              engine 'ic_screen'   (OLS on features with |t_NW| >= ic_t_min)
    3. redundancy             rank_corr, cluster_features, select_by_cluster
                              engine 'cluster'     (OLS on one feature per correlation cluster)
                              engine 'composite'   (OLS on THEMES composites)
    4. regularization         purged_folds, xs_mse, fit_cv
                              engines 'ridge_cv', 'lasso_cv', 'enet_cv', 'pcr_cv'
                              (penalty or k chosen by purged blocked cross-validation)

Cross-validation folds are contiguous blocks of training dates. The CV loss
is the cross-sectional squared error (forecast and realized demeaned within
each date): a long-short book uses only the differences between stocks. Training rows
within h trading days of a validation block are dropped (purged), because a
row's target spans the next h days and would overlap the validation targets.
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import enet_path

import signal_engines as se


def horizon_of(target):
    """h from a target name 'fwd_{h}d_ret'."""
    return int(target.split('_')[1].rstrip('d'))


# ─────────────────────────────────────────────────────────────────────
# 1. Economic pruning
# ─────────────────────────────────────────────────────────────────────

MOM_WINDOWS = [1, 2, 5, 10, 20, 30]

# skew = iv_25d_put - iv_atm exactly. log_saleq and log_revtq are the same
# quantity for almost every firm.
ECONOMIC_DROP = ['skew', 'log_saleq']


def add_momentum_segments(panel):
    """Replace the nested windows mom_1d, mom_2d, ... mom_30d by log returns
    over disjoint segments of past days:

        seg_1_1   = log(1 + mom_1d)                       day t
        seg_2_2   = log(1 + mom_2d)  - log(1 + mom_1d)    day t-1
        seg_3_5   = log(1 + mom_5d)  - log(1 + mom_2d)    days t-4 .. t-2
        ...
        seg_21_30 = log(1 + mom_30d) - log(1 + mom_20d)

    The windows are compounded returns, so the split is exact. Returns
    (panel with the segment columns added, list of segment names)."""
    logs = {w: np.log1p(panel[f'mom_{w}d'].astype(float).clip(lower=-0.99))
            for w in MOM_WINDOWS}
    names, prev = [], None
    for w in MOM_WINDOWS:
        name = f"seg_{1 if prev is None else prev + 1}_{w}"
        panel[name] = logs[w] if prev is None else logs[w] - logs[prev]
        names.append(name)
        prev = w
    return panel, names


def economic_features(feature_cols, segments):
    """The 56 features with ECONOMIC_DROP removed and the momentum windows
    replaced by their disjoint segments."""
    mom = [f'mom_{w}d' for w in MOM_WINDOWS]
    out = [c for c in feature_cols if c not in ECONOMIC_DROP and c not in mom]
    return out + list(segments)


# ─────────────────────────────────────────────────────────────────────
# 2. IC screening
# ─────────────────────────────────────────────────────────────────────

def demeaned_ranks(df, cols):
    """Percentile ranks within each date, minus their date mean. NaN stays NaN."""
    R = df.groupby('date')[cols].rank(pct=True)
    return R - R.groupby(df['date']).transform('mean')


def daily_ic(df, feature_cols, target):
    """Rank IC of every feature with the target on every date:
    a DataFrame indexed by date with one column per feature. A feature's
    missing values are left out of that feature's IC."""
    sub = df.loc[df[target].notna(), ['date'] + list(feature_cols) + [target]]
    R = demeaned_ranks(sub, list(feature_cols) + [target])
    X, y = R[feature_cols], R[target]
    seen = X.notna()
    X = X.fillna(0.0)
    by = sub['date']
    num = X.mul(y, axis=0).groupby(by).sum()
    sxx = (X ** 2).groupby(by).sum()
    syy = seen.mul(y ** 2, axis=0).groupby(by).sum()
    return (num / np.sqrt(sxx * syy)).replace([np.inf, -np.inf], np.nan)


def nw_tstat(x, lags):
    """t-statistic of the mean of x with the Newey-West (Bartlett) variance

        s2 = g0 + 2 sum_{l=1}^{L} (1 - l/(L+1)) g_l

    where g_l is the lag-l autocovariance."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    T = len(x)
    if T < 3:
        return np.nan
    u = x - x.mean()
    s2 = u @ u / T
    for lag in range(1, min(lags, T - 1) + 1):
        s2 += 2 * (1 - lag / (lags + 1)) * (u[lag:] @ u[:-lag]) / T
    return x.mean() / np.sqrt(s2 / T) if s2 > 0 else np.nan


def ic_summary(ic, h, nw_lags=None):
    """Per feature: mean daily IC and three t-statistics of it.

    t_naive    treats the daily ICs as independent
    t_nw       Newey-West with nw_lags lags (default h - 1: the overlap of h-day targets)
    t_nonovl   plain t on every h-th date only (non-overlapping targets)"""
    L = h - 1 if nw_lags is None else nw_lags
    rows = {}
    for c in ic.columns:
        s = ic[c].dropna()
        sub = s.iloc[::h]
        rows[c] = {'mean_ic': s.mean(),
                   't_naive': s.mean() / s.std() * np.sqrt(len(s)) if len(s) > 2 else np.nan,
                   't_nw': nw_tstat(s, L),
                   't_nonovl': sub.mean() / sub.std() * np.sqrt(len(sub)) if len(sub) > 2 else np.nan,
                   'days': len(s)}
    return pd.DataFrame(rows).T


def select_by_ic(train, feature_cols, target, t_min=3.0, min_keep=3):
    """Features whose Newey-West |t| of mean IC over the training rows is
    at least t_min (at least min_keep: the largest |t| otherwise).
    Returns (list of features, ic_summary table)."""
    stats = ic_summary(daily_ic(train, feature_cols, target), horizon_of(target))
    keep = stats.index[stats['t_nw'].abs() >= t_min]
    if len(keep) < min_keep:
        keep = stats['t_nw'].abs().nlargest(min_keep).index
    return [c for c in feature_cols if c in set(keep)], stats


# ─────────────────────────────────────────────────────────────────────
# 3. Redundancy: correlation clusters and thematic composites
# ─────────────────────────────────────────────────────────────────────

def rank_corr(df, feature_cols):
    """Cross-sectional Spearman correlation of the features: the correlation
    of within-date demeaned ranks, pooled over dates."""
    return demeaned_ranks(df, list(feature_cols)).fillna(0.0).corr().fillna(0.0)


def cluster_features(C, corr_threshold=0.7):
    """Average-linkage clusters on the distance 1 - |rho|, cut where the
    average |rho| between clusters falls below corr_threshold.
    Returns (Series feature -> cluster id, linkage matrix)."""
    D = (1.0 - C.abs()).clip(lower=0.0).to_numpy()
    np.fill_diagonal(D, 0.0)
    Zl = linkage(squareform(D, checks=False), method='average')
    ids = fcluster(Zl, t=1.0 - corr_threshold, criterion='distance')
    return pd.Series(ids, index=C.index, name='cluster'), Zl


def select_by_cluster(train, feature_cols, target, corr_threshold=0.7):
    """One feature per correlation cluster: the member with the largest
    Newey-West |t| of mean IC. Returns (features, clusters, ic_summary)."""
    clusters, _ = cluster_features(rank_corr(train, feature_cols), corr_threshold)
    stats = ic_summary(daily_ic(train, feature_cols, target), horizon_of(target))
    score = stats['t_nw'].abs().reindex(clusters.index).fillna(0.0)
    reps = score.groupby(clusters).idxmax()
    return [c for c in feature_cols if c in set(reps)], clusters, stats


THEMES = {
    'value':         ['book_to_market', 'ep_ratio', 'cfp_ratio', 'div_yield'],
    'profitability': ['roa', 'roe', 'profit_margin', 'gross_margin', 'ocf_to_assets',
                      'fcf_to_assets', 'accruals', 'sga_to_sales', 'asset_turnover',
                      'inventory_turnover'],
    'leverage':      ['debt_to_assets', 'debt_to_equity', 'net_debt_to_equity',
                      'current_ratio', 'cash_ratio', 'interest_coverage'],
    'growth':        ['asset_growth', 'sales_growth', 'earnings_growth', 'capex_to_assets'],
    'size':          ['log_atq', 'log_saleq', 'log_revtq', 'log_ltq', 'log_cheq',
                      'log_ppentq', 'log_market_cap'],
    'reversal':      ['mom_1d', 'mom_2d', 'mom_5d'],
    'momentum':      ['mom_10d', 'mom_20d', 'mom_30d'],
    'liquidity':     ['log_dvol_1d', 'log_dvol_2d', 'log_dvol_5d', 'log_dvol_10d',
                      'log_dvol_20d', 'log_dvol_30d', 'turnover_5d', 'turnover_20d',
                      'amihud_5d', 'amihud_20d', 'abnormal_vol'],
    'volatility':    ['rvol_5d', 'rvol_10d', 'rvol_20d', 'rvol_30d',
                      'iv_atm', 'iv_25d_put', 'iv_25d_call'],
    'skew':          ['skew'],
}


def add_composites(df, feature_cols, signs):
    """One column per theme: the average over its members of the signed,
    within-date demeaned percentile rank (signs: +1 or -1 per feature).
    Returns (df with columns 'theme_<name>', list of those names)."""
    R = demeaned_ranks(df, list(feature_cols))
    names = []
    for theme, members in THEMES.items():
        m = [c for c in members if c in R.columns]
        if not m:
            continue
        name = f'theme_{theme}'
        df[name] = (R[m] * signs.reindex(m).fillna(1.0).values).mean(axis=1)
        names.append(name)
    return df, names


# ─────────────────────────────────────────────────────────────────────
# 4. Regularization with purged blocked cross-validation
# ─────────────────────────────────────────────────────────────────────

RIDGE_GRID = np.logspace(0, 11, 45)       # penalty on sum b^2 (standardized features)
N_ALPHAS = 30                             # lasso / elastic-net grid: alpha_max down to alpha_max / 1e3
ENET_L1_RATIO = 0.5


def purged_folds(dates, h, n_folds=5):
    """[(train_idx, valid_idx)]: n_folds contiguous blocks of dates; training
    rows less than h trading days from the validation block are removed."""
    u = np.unique(dates)
    pos = np.searchsorted(u, dates)
    out = []
    for b in np.array_split(np.arange(len(u)), n_folds):
        lo, hi = b[0], b[-1]
        valid = (pos >= lo) & (pos <= hi)
        train = (pos <= lo - h) | (pos >= hi + h)
        if train.sum() and valid.sum():
            out.append((np.where(train)[0], np.where(valid)[0]))
    return out


def demean_by_date(V, dates):
    """Subtract each date's mean from V (rows = observations; V may have
    extra columns, one per grid value)."""
    codes, _ = pd.factorize(dates)
    cnt = np.bincount(codes).astype(float)
    V = np.asarray(V, dtype=float)
    if V.ndim == 1:
        return V - (np.bincount(codes, V) / cnt)[codes]
    means = np.vstack([np.bincount(codes, V[:, j]) for j in range(V.shape[1])]).T / cnt[:, None]
    return V - means[codes]


def xs_mse(P, y, dates):
    """Cross-sectional mean squared error of each column of P (n x grid):
    forecast and realized are both demeaned within each date, so the common
    move of each date, which no cross-sectional signal predicts and a
    long-short book does not hold, is left out."""
    E = demean_by_date(P, dates) - demean_by_date(y, dates)[:, None]
    return (E ** 2).mean(axis=0)


def _paths(Z, y, Zv, method, grid):
    """Validation forecasts (rows of Zv) x grid values for one training set."""
    mu, ym = Z.mean(0), y.mean()
    Zc, yc = Z - mu, y - ym
    if method in ('ridge', 'pcr'):
        U, s, Vt = np.linalg.svd(Zc, full_matrices=False)
        uy = U.T @ yc
        Pv = (Zv - mu) @ Vt.T
        cols = []
        for g in grid:
            f = (s / (s ** 2 + g) if method == 'ridge'
                 else np.where(np.arange(len(s)) < g, 1.0 / np.where(s > 0, s, 1.0), 0.0))
            cols.append(ym + Pv @ (f * uy))
        return np.column_stack(cols)
    l1 = 1.0 if method == 'lasso' else ENET_L1_RATIO
    _, coefs, _ = enet_path(Zc, yc, l1_ratio=l1, alphas=grid, max_iter=5000)
    return ym + (Zv - mu) @ coefs


def _grid(Z, y, method):
    if method == 'ridge':
        return RIDGE_GRID
    if method == 'pcr':
        return np.arange(1, Z.shape[1] + 1)
    l1 = 1.0 if method == 'lasso' else ENET_L1_RATIO
    amax = np.abs((Z - Z.mean(0)).T @ (y - y.mean())).max() / (len(y) * l1)
    return amax * np.logspace(0, -3, N_ALPHAS)


def fit_cv(d, method, h, n_folds=5):
    """Fit method in {'ridge', 'lasso', 'enet', 'pcr'} on the prepared design
    d (signal_engines.prepare_design). The penalty or number of components
    minimizes the cross-sectional MSE (xs_mse) over purged blocked folds.

    Returns (forecast for d['Z_pred'], info) where info holds 'param' (the
    chosen penalty or k), 'coef' (Series over d['cols']) and 'cv_mse'
    (cross-sectional CV MSE over the grid)."""
    Z, y, Zp, dates = d['Z_train'], d['y'], d['Z_pred'], d['dates']
    grid = _grid(Z, y, method)
    mse = np.zeros(len(grid))
    for tr, va in purged_folds(dates, h, n_folds):
        mse += xs_mse(_paths(Z[tr], y[tr], Z[va], method, grid), y[va], dates[va]) * len(va)
    best = grid[int(np.argmin(mse))]

    mu, ym = Z.mean(0), y.mean()
    if method in ('ridge', 'pcr'):
        U, s, Vt = np.linalg.svd(Z - mu, full_matrices=False)
        f = (s / (s ** 2 + best) if method == 'ridge'
             else np.where(np.arange(len(s)) < best, 1.0 / np.where(s > 0, s, 1.0), 0.0))
        b = Vt.T @ (f * (U.T @ (y - ym)))
    else:
        l1 = 1.0 if method == 'lasso' else ENET_L1_RATIO
        _, coefs, _ = enet_path(Z - mu, y - ym, l1_ratio=l1, alphas=[best], max_iter=5000)
        b = coefs[:, 0]
    info = {'param': best, 'coef': pd.Series(b, index=d['cols']),
            'cv_mse': pd.Series(mse / len(y), index=grid)}
    return ym + (Zp - mu) @ b, info


# ─────────────────────────────────────────────────────────────────────
# Engines (signal_engines signature)
# ─────────────────────────────────────────────────────────────────────

def _ols_on(panel, cols, form_date, universe, target, kw):
    keep = {k: kw[k] for k in ('lookback_days', 'square', 'winsorize', 'min_obs') if k in kw}
    return se.sklearn_engine(panel, cols, form_date, universe, target, method='ols', **keep)


def ic_screen_engine(panel, feature_cols, form_date, universe, target,
                     ic_t_min=3.0, lookback_days=365, **kw):
    """OLS on the features with Newey-West |t| >= ic_t_min in the training window."""
    train = se.training_window(panel, form_date, target, lookback_days)
    if len(train) < 500:
        return pd.Series(dtype=float)
    cols, _ = select_by_ic(train, feature_cols, target, t_min=ic_t_min)
    return _ols_on(panel, cols, form_date, universe, target,
                   dict(kw, lookback_days=lookback_days))


def cluster_engine(panel, feature_cols, form_date, universe, target,
                   cluster_corr=0.7, lookback_days=365, **kw):
    """OLS on one representative per correlation cluster of the training window."""
    train = se.training_window(panel, form_date, target, lookback_days)
    if len(train) < 500:
        return pd.Series(dtype=float)
    cols, _, _ = select_by_cluster(train, feature_cols, target, corr_threshold=cluster_corr)
    return _ols_on(panel, cols, form_date, universe, target,
                   dict(kw, lookback_days=lookback_days))


def composite_engine(panel, feature_cols, form_date, universe, target,
                     lookback_days=365, **kw):
    """OLS on the THEMES composites. Each member enters with the sign of its
    mean IC in the training window."""
    train = se.training_window(panel, form_date, target, lookback_days)
    if len(train) < 500:
        return pd.Series(dtype=float)
    signs = np.sign(daily_ic(train, feature_cols, target).mean()).replace(0, 1.0)
    start = form_date - pd.Timedelta(days=lookback_days)
    sub = panel[(panel['date'] >= start) & (panel['date'] <= form_date)].copy()
    sub, names = add_composites(sub, feature_cols, signs)
    return _ols_on(sub, names, form_date, universe, target,
                   dict(kw, lookback_days=lookback_days, winsorize=False, square=False))


def cv_engine(panel, feature_cols, form_date, universe, target, method,
              lookback_days=365, square=False, winsorize=False, n_folds=5, **kw):
    """Ridge, lasso, elastic net or PCR with the penalty or k chosen by
    purged blocked cross-validation inside the training window."""
    d = se.prepare_design(panel, feature_cols, form_date, universe, target,
                          lookback_days=lookback_days, square=square, winsorize=winsorize)
    if d is None:
        return pd.Series(dtype=float)
    pred, _ = fit_cv(d, method, horizon_of(target), n_folds)
    return se.forecast(d, pred)


def _cv(method):
    def engine(*a, **kw):
        return cv_engine(*a, method=method, **kw)
    engine.__name__ = f'{method}_cv_engine'
    return engine


se.ENGINES.update({
    'ic_screen': ic_screen_engine,
    'cluster': cluster_engine,
    'composite': composite_engine,
    'ridge_cv': _cv('ridge'),
    'lasso_cv': _cv('lasso'),
    'enet_cv': _cv('enet'),
    'pcr_cv': _cv('pcr'),
})
