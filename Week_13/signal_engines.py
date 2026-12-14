"""
signal_engines.py

Signal engines for signal_mvo_backtest.py. This is the only file to edit
to try a different signal generator.

An engine is a function

    engine(panel, feature_cols, form_date, universe, target, **kw) -> pd.Series

    panel         daily feature panel from signal_data.build_daily_panel
    feature_cols  feature columns to use
    form_date     rebalance date (close of the last trading day of a month)
    universe      set of permnos to forecast on form_date
    target        forward-return column, e.g. 'fwd_21d_ret'
    kw            engine options from the command line (alpha, lookback_days)

It returns a forecast of `target` indexed by permno. It may only use panel
rows whose target is already realized at the close of form_date;
training_window() gives exactly those rows.

The forecast is used directly as the alpha of the mean-variance optimizer,
in return units, so its scale matters as well as its order.

To add an engine: write a function with the signature above and add it to
ENGINES. Then run  signal_mvo_backtest.py --engine NAME.
"""

from functools import partial

import numpy as np
import pandas as pd
import os

import lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


WINSOR_Q = 0.01     # --winsorize clips each feature to its [1%, 99%] range on each date


def winsorize_by_date(X, dates, q=WINSOR_Q):
    """Clip every column of X to its cross-sectional [q, 1 - q] quantiles,
    computed separately on each date. NaNs are left as they are."""
    X = X.astype(float)
    g = X.groupby(dates.values)
    lo = g.quantile(q).reindex(dates.values).to_numpy()
    hi = g.quantile(1 - q).reindex(dates.values).to_numpy()
    return X.clip(lower=lo, upper=hi)


def training_window(panel, form_date, target, lookback_days):
    """Panel rows in the trailing lookback window whose target is known at
    the close of form_date.

    The target of row t is the return over t+1 .. t+h, so row t is usable
    only if t+h <= form_date.
    """
    h = int(target.split('_')[1].rstrip('d'))
    dates = np.sort(panel.loc[panel['date'] < form_date, 'date'].unique())
    if len(dates) < h:
        return panel.iloc[0:0]
    cutoff = dates[-h]
    start = form_date - pd.Timedelta(days=lookback_days)
    return panel[(panel['date'] >= start) & (panel['date'] < cutoff)
                 & panel[target].notna()]


def sklearn_engine(panel, feature_cols, form_date, universe, target,
                   method='ols', alpha=0.1, lookback_days=365, min_obs=500,
                   square=False, winsorize=False, n_components=10,
                   gb_trees=200, gb_learning_rate=0.05, gb_depth=3, gb_min_leaf=500,
                   gb_subsample=0.5, **_):
    """Pooled regression of the forward return on the features over the
    trailing window, then a forecast for the universe on form_date.

    Missing values are filled with training medians. Features are
    standardized with training moments.

    winsorize=True first clips each feature to its [1%, 99%] cross-sectional
    range on each date (training dates and form_date alike).
    square=True appends the square of every standardized feature as an
    additional regressor (k features -> 2k), then fits the same model.

    method='pcr' (principal components regression): PCA of the standardized
    (and squared, if square=True) training features, OLS of the target on
    the first n_components component scores, prediction through the same
    projection. n_components is capped at the number of features.

    method='gradientboosting': LightGBM regression trees, squared-error loss
    on the forward return (so the forecast is a conditional mean in return
    units, as for OLS). gb_trees boosting rounds, learning rate
    gb_learning_rate, trees of depth gb_depth (at most 2^depth leaves), at
    least gb_min_leaf training rows per leaf, a random gb_subsample of rows
    per tree. Standardizing does not change a tree.
    """
    d = prepare_design(panel, feature_cols, form_date, universe, target,
                       lookback_days=lookback_days, min_obs=min_obs,
                       square=square, winsorize=winsorize)
    if d is None:
        return pd.Series(dtype=float)
    Z_train, Z_pred = d['Z_train'], d['Z_pred']

    models = {
        'ols': lambda: LinearRegression(),
        'ridge': lambda: Ridge(alpha=alpha),
        'pcr': lambda: make_pipeline(
            PCA(n_components=min(n_components, Z_train.shape[1])), LinearRegression()),
        'lasso': lambda: Lasso(alpha=alpha, max_iter=5000),
        'randomforest': lambda: RandomForestRegressor(
            n_estimators=100, max_depth=5, min_samples_leaf=50,
            random_state=42, n_jobs=-1),
        'gradientboosting': lambda: lgb.LGBMRegressor(
            objective='regression', n_estimators=gb_trees,
            learning_rate=gb_learning_rate, max_depth=gb_depth,
            num_leaves=2 ** gb_depth, min_child_samples=gb_min_leaf,
            subsample=gb_subsample, subsample_freq=1, random_state=42,
            n_jobs=min(16, os.cpu_count() or 1), force_col_wise=True, verbose=-1),
    }
    model = models[method]()
    model.fit(Z_train, d['y'])
    return forecast(d, model.predict(Z_pred))


def prepare_design(panel, feature_cols, form_date, universe, target,
                   lookback_days=365, min_obs=500, square=False, winsorize=False):
    """The design every engine shares: training rows from training_window,
    the universe rows on form_date, optional per-date winsorizing, median
    fill (training medians), zero-variance columns dropped, standardizing
    with training moments, optional squares.

    Returns None if there is too little data, else a dict with
    Z_train, y, dates (training row dates), Z_pred, permnos (of the Z_pred
    rows), cols (column names of Z)."""
    train = training_window(panel, form_date, target, lookback_days)
    current = panel[(panel['date'] == form_date) & panel['permno'].isin(universe)]
    if len(train) < min_obs or len(current) == 0:
        return None

    X_train = train[feature_cols].astype(float)
    X_cur = current[feature_cols].astype(float)
    if winsorize:
        X_train = winsorize_by_date(X_train, train['date'])
        X_cur = winsorize_by_date(X_cur, current['date'])
    med = X_train.median()
    X_train = X_train.fillna(med)
    X_pred = X_cur.fillna(med)
    good = X_train.columns[X_train.std() > 0]
    X_train, X_pred = X_train[good], X_pred[good].fillna(0.0)

    scaler = StandardScaler().fit(X_train.values)
    Z_train = scaler.transform(X_train.values)
    Z_pred = scaler.transform(X_pred.values)
    cols = list(good)
    if square:
        Z_train = np.hstack([Z_train, Z_train ** 2])
        Z_pred = np.hstack([Z_pred, Z_pred ** 2])
        cols = cols + [c + '^2' for c in good]
    return {'Z_train': Z_train, 'y': train[target].values.astype(float),
            'dates': train['date'].values, 'Z_pred': Z_pred,
            'permnos': current['permno'].values, 'cols': cols}


def forecast(d, pred):
    """Forecast Series indexed by permno (one value per permno)."""
    return pd.Series(pred, index=d['permnos']).groupby(level=0).first()


ENGINES = {
    'ols': partial(sklearn_engine, method='ols'),
    'ridge': partial(sklearn_engine, method='ridge'),
    'pcr': partial(sklearn_engine, method='pcr'),
    'lasso': partial(sklearn_engine, method='lasso'),
    'randomforest': partial(sklearn_engine, method='randomforest'),
    'gradientboosting': partial(sklearn_engine, method='gradientboosting'),
}

# Pruning engines (signal_pruning.py) register themselves here.
import signal_pruning  # noqa: E402,F401
