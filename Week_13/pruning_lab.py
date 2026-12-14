"""
pruning_lab.py

Support for signal_pruning.ipynb: the same data, universe, rebalance dates
and walk-forward as signal_mvo_backtest.py, without the MVO.

Forecasts are cached under the key signal_mvo_backtest.py uses, so an MVO
run with the same settings, e.g.

    python signal_mvo_backtest.py --start 2000-01-01 --end 2005-12-31 \\
        --engine lasso_cv --winsorize

reuses the notebook's forecasts.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import signal_data as sd
import signal_engines as se
import signal_mvo_backtest as smb
import signal_pruning as sp
import signal_universe as su
from signal_mvo_backtest import mb

START, END = '2000-01-01', '2005-12-31'
UNIVERSE_SIZE, H, REBALANCE, TRAIN_LOOKBACK, ALPHA = 500, 5, 5, 365, 0.1
GROUPS = ['fund', 'pv', 'iv']
TARGET = f'fwd_{H}d_ret'


def load():
    """(panel, feature_cols, groups, membership, universe tag, form dates),
    exactly as signal_mvo_backtest.py builds them (from the caches)."""
    universe, membership = su.load_or_build_universe(None, UNIVERSE_SIZE, START, END, 'month')
    first_form = (pd.Timestamp(START).to_period('M') - 1).to_timestamp()
    panel_start = (first_form - pd.Timedelta(days=TRAIN_LOOKBACK + 120)).strftime('%Y-%m-%d')
    panel, groups = sd.build_daily_panel(None, panel_start, END, membership['permno'].unique(),
                                         horizons=[H], cache_tag=f"_{universe}")
    feature_cols = [c for g in GROUPS for c in groups[g]]
    form_dates = smb.rebalance_dates(panel['date'].unique(), START, END, REBALANCE)
    return panel, feature_cols, groups, membership, universe, form_dates


def engine_tag(engine, ic_t_min=3.0, cluster_corr=0.7):
    """The engine part of signal_mvo_backtest's cache key."""
    if engine == 'ic_screen':
        return f"icscreen_t{mb._g(ic_t_min)}"
    if engine == 'cluster':
        return f"cluster_r{mb._g(cluster_corr)}"
    return engine


def walk_forward(panel, feature_cols, membership, universe, form_dates, engine,
                 tag=None, winsorize=True, ic_t_min=3.0, cluster_corr=0.7):
    """Forecasts on every form date (permno, form_date, alpha, realized).
    tag replaces the engine part of the cache key (for a custom feature set)."""
    key = (f"{tag or engine_tag(engine, ic_t_min, cluster_corr)}"
           f"{'_win' if winsorize else ''}_a{mb._g(ALPHA)}_{'-'.join(GROUPS)}_h{H}"
           f"_rb{REBALANCE}_lb{TRAIN_LOOKBACK}_{universe}_{START}_{END}")
    kw = dict(alpha=ALPHA, lookback_days=TRAIN_LOOKBACK, square=False, winsorize=winsorize,
              ic_t_min=ic_t_min, cluster_corr=cluster_corr)
    return smb.build_alphas(panel, feature_cols, membership, form_dates, engine, TARGET,
                            kw, key)


def per_rebalance(al):
    """Per rebalance: rank IC (0 if the forecast is flat), and the sums
    behind the calibration slope and the cross-sectional R^2 (forecast and
    realized demeaned within the date)."""
    rows = []
    for fd, g in al.dropna(subset=['realized']).groupby('form_date'):
        if len(g) < 20:
            continue
        p = (g['alpha'] - g['alpha'].mean()).to_numpy()
        r = (g['realized'] - g['realized'].mean()).to_numpy()
        flat = p.std() < 1e-10
        rows.append({'form_date': fd,
                     'ic': 0.0 if flat else spearmanr(g['alpha'], g['realized'])[0],
                     'flat': flat, 'pr': p @ r, 'pp': p @ p, 'rr': r @ r,
                     'ee': (r - p) @ (r - p), 'sd_pred': p.std()})
    return pd.DataFrame(rows).set_index('form_date')


def quality(alphas):
    """One row per method, over all rebalances:

    mean IC, t(IC)  rank IC; rebalances are h days apart, so targets do not overlap
    hit rate        share of rebalances on which the forecast's IC is positive
    slope           pooled calibration slope sum(p r) / sum(p p), 1 = calibrated
    """
    rows = {}
    for name, al in alphas.items():
        q = per_rebalance(al)
        n = len(q)
        rows[name] = {'mean IC': q['ic'].mean(),
                      't(IC)': q['ic'].mean() / q['ic'].std() * np.sqrt(n),
                      'hit rate': (q['ic'] > 0).mean(),
                      'slope': q['pr'].sum() / q['pp'].sum() if q['pp'].sum() > 0 else np.nan}
    return pd.DataFrame(rows).T
