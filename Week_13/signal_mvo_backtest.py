"""
Walk-forward MVO on predicted returns from fundamental, price-volume and
implied-vol signals.

Pipeline (all data from WRDS, cached under ./cache):

1. Universe: top N companies by market cap, reselected at each month end
   (signal_universe.py).
2. Daily panel: Compustat quarterly ratios (point in time on rdq), CRSP
   price-volume features, OptionMetrics implied vols and skew, and the
   target fwd_{h}d_ret = return over the next h trading days
   (signal_data.py).
3. Signals: every h trading days a signal engine (OLS by default) is fit on
   the trailing window and predicts the next h-day return of every stock in
   the current universe (signal_engines.py). The prediction is the alpha,
   in return units.
4. Walk-forward MVO with turnover control, rebalanced every h trading days,
   covariance scaled to h days (mvo_walkforward.py, built on the Week 12
   covariance models and optimizer).
5. Report and plot: the Week 12 reporter, plus a signal-quality block
   (rank IC and calibration of the predicted returns).

Files
    signal_universe.py      top-N market-cap universe, monthly
    signal_data.py          feature panel from WRDS
    signal_engines.py       signal engines; add one here and pass --engine NAME
    mvo_walkforward.py      walk-forward MVO
    signal_mvo_backtest.py  this driver

Example:

    python3 signal_mvo_backtest.py --start 2000-01-01 --end 2005-12-31
    python3 signal_mvo_backtest.py --horizon 10 --features pv,iv --engine ridge --alpha 10
    python3 signal_mvo_backtest.py --stratified 5     # top minus bottom quintile, no MVO
"""

import contextlib
import io
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import mvo_walkforward as wf
import signal_data as sd
import signal_engines as se
import signal_universe as su

mb = wf.mb                       # Week 12 backtester module (reporter)
FEATURE_GROUPS = ('fund', 'pv', 'iv')


def rebalance_dates(calendar, start, end, every):
    """Every `every` trading days, starting at the last trading day before
    start. The last date is before the last trading day on or before end,
    so every book is held at least one day."""
    cal = pd.DatetimeIndex(np.sort(calendar))
    cal = cal[cal <= pd.Timestamp(end)]
    i0 = cal.searchsorted(pd.Timestamp(start)) - 1
    if i0 < 0:
        raise SystemExit("panel has no trading day before --start")
    return list(cal[i0:-1:every])


def universe_on(membership, form_date):
    """Permnos in the latest list selected on or before form_date."""
    sel = membership.loc[membership['selection_date'] <= form_date, 'selection_date']
    if sel.empty:
        raise ValueError(f"no universe list selected by {form_date.date()}")
    return set(membership.loc[membership['selection_date'] == sel.max(), 'permno'].astype(int))


def build_alphas(panel, feature_cols, membership, form_dates, engine, target,
                 engine_kw, cache_key, overwrite=False):
    """Predicted target for every universe stock on every form date.

    Returns permno, form_date, alpha (predicted return), realized (the
    realized target, used only for the signal-quality report).
    overwrite=True recomputes the forecasts and replaces the cached file.
    """
    path = sd.cache_path(f"alphas_{cache_key}.pkl")
    if not overwrite:
        try:
            out = pd.read_pickle(path)
            print(f"Loading cached alphas {path}")
            return flatten_null_alphas(out)
        except FileNotFoundError:
            pass

    nf = f"{len(feature_cols)} features" + (
        f" + {len(feature_cols)} squares" if engine_kw.get('square') else '')
    print(f"\nPredicting {target}: engine={engine}, {nf}, {len(form_dates)} rebalance dates")
    fn = se.ENGINES[engine]
    realized = panel.set_index(['date', 'permno'])[target]
    realized = realized[~realized.index.duplicated()]
    out = []
    for k, fd in enumerate(form_dates):
        univ = universe_on(membership, fd)
        pred = fn(panel, feature_cols, fd, univ, target, **engine_kw).dropna()
        if pred.empty:
            print(f"  [{k+1}/{len(form_dates)}] {fd.date()} no prediction")
            continue
        df = pd.DataFrame({'permno': pred.index.astype(int), 'form_date': fd,
                           'alpha': pred.values})
        df['realized'] = realized.reindex(
            pd.MultiIndex.from_arrays([[fd] * len(df), df['permno']])).values
        out.append(df)
        if (k + 1) % 25 == 0 or k == 0:
            print(f"  [{k+1}/{len(form_dates)}] {fd.date()}  {len(df)} of {len(univ)} "
                  f"universe stocks  alpha sd {df['alpha'].std()*1e4:.0f} bp")
    out = pd.concat(out, ignore_index=True)
    out.to_pickle(path)
    return flatten_null_alphas(out)


NULL_ALPHA_SD = 1e-8   # return units: a cross-section with less spread carries no signal


def flatten_null_alphas(al):
    """On form dates where the forecast does not vary across stocks (sd
    below NULL_ALPHA_SD, e.g. a penalized fit with every coefficient zero)
    set every alpha to that date's mean, so round-off differences of order
    1e-13 do not reach the optimizer. A constant alpha gives a flat
    long-short book."""
    al = al.copy()
    g = al.groupby('form_date')['alpha']
    null = g.transform('std').fillna(0.0) < NULL_ALPHA_SD
    al.loc[null, 'alpha'] = g.transform('mean')[null]
    return al


def signal_report(al, target):
    """Rank IC, and calibration of the predicted returns: the slope of
    realized on predicted (cross-sectionally demeaned). A calibrated
    forecast in return units has slope 1."""
    rows = []
    for fd, g in al.dropna(subset=['realized']).groupby('form_date'):
        if len(g) < 20:
            continue
        p = g['alpha'] - g['alpha'].mean()
        r = g['realized'] - g['realized'].mean()
        flat = p.std() < NULL_ALPHA_SD        # constant forecast: no IC, no slope
        rows.append({'ic': np.nan if flat else spearmanr(g['alpha'], g['realized'])[0],
                     'slope': np.nan if flat else (p @ r) / (p @ p),
                     'sd_pred': p.std(), 'sd_real': r.std()})
    q = pd.DataFrame(rows)
    lines = ["=" * 80,
             f"SIGNAL QUALITY (alpha = predicted {target}, one cross-section per rebalance)",
             "=" * 80]
    if len(q):
        ic = q['ic'].dropna()                 # a constant forecast has no rank IC
        n, m, sd = len(ic), ic.mean(), ic.std()
        lines += [
            f"rebalances:                         {len(q)}",
            f"mean rank IC:                       {m:+.4f}   (t = {m / sd * np.sqrt(n):+.2f}, "
            f"IC > 0 in {(ic > 0).mean():.0%})",
            f"cross-sectional sd, predicted:      {q['sd_pred'].mean()*100:.2f}%",
            f"cross-sectional sd, realized:       {q['sd_real'].mean()*100:.2f}%",
            f"calibration slope realized~pred:    {q['slope'].mean():+.3f}   (median "
            f"{q['slope'].median():+.3f}; 1 = calibrated, < 1 = overconfident)"]
    return '\n'.join(lines + ["=" * 80, ""]) + '\n'


def engine_tag(args):
    """Engine name plus its own parameters, for file names and cache keys."""
    if args.engine == 'pcr':
        return f"pcr{args.pcr_components}"
    if args.engine == 'ic_screen':
        return f"icscreen_t{mb._g(args.ic_t_min)}"
    if args.engine == 'cluster':
        return f"cluster_r{mb._g(args.cluster_corr)}"
    if args.engine == 'gradientboosting':
        return (f"gbm_t{args.gb_trees}_lr{mb._g(args.gb_learning_rate)}_d{args.gb_depth}"
                f"_ml{args.gb_min_leaf}_ss{mb._g(args.gb_subsample)}")
    return args.engine


def engine_desc(args):
    if args.engine == 'ic_screen':
        return f"OLS on features with Newey-West |t| of mean IC >= {args.ic_t_min}, "
    if args.engine == 'cluster':
        return f"OLS on one feature per |rank corr| >= {args.cluster_corr} cluster, "
    if args.engine == 'composite':
        return "OLS on thematic composites (signal_pruning.THEMES), "
    if args.engine.endswith('_cv'):
        return "penalty or k by purged blocked 5-fold CV, "
    if args.engine == 'pcr':
        return f"k={args.pcr_components} principal components of the features, "
    if args.engine == 'gradientboosting':
        return (f"LightGBM, {args.gb_trees} trees, learning rate {args.gb_learning_rate}, "
                f"depth {args.gb_depth}, min {args.gb_min_leaf} rows per leaf, "
                f"row subsample {args.gb_subsample}, ")
    return ''


def report_stem(args, config, groups):
    parts = [f"signals_{engine_tag(args)}"
             + ('_sq' if args.square_features else '')
             + ('_win' if args.winsorize else ''),
             '-'.join(groups), f"top{args.universe_size}",
             f"h{args.horizon}", f"rb{args.rebalance_days}"]
    if args.stratified:
        parts += [f"strat{args.stratified}", 'lo' if args.long_only else 'ls']
        if not args.long_only:
            parts.append(f"gl{mb._g(args.gross_leverage)}")
        stem = mb.report_stem(args.start, args.end, args.cost, stratified=True)
        return '_'.join(parts) + stem.removeprefix('momentum_decile')
    if not args.long_only:
        parts.append('gcap' if args.gross_cap_only else 'gfix')
    stem = mb.report_stem(args.start, args.end, args.cost, stratified=False, **config)
    return '_'.join(parts) + stem.removeprefix('momentum')


def report_header(args, config, feature_cols, universe):
    lines = ["SIGNAL MVO BACKTEST REPORT (walk-forward, with turnover)",
             f"generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
             f"command:   {' '.join(sys.argv)}",
             f"period:    {args.start} to {args.end}",
             f"cost_bps:  {args.cost}",
             f"universe:  {universe} (top {args.universe_size} companies by market cap, "
             f"reselected monthly)",
             f"engine:    {args.engine} ("
             f"{engine_desc(args)}"
             f"alpha={args.alpha}, train lookback {args.train_lookback} calendar days)",
             (f"portfolio: stratified, {args.stratified} quantiles of alpha, equal weight, "
              f"{'top quantile' if args.long_only else 'long top / short bottom'} (no optimizer)"
              if args.stratified else
              f"covariance: two-stage PCA, {args.n_factors} factors, {args.lookback} calendar-day lookback"),
             f"squares:   {'yes, squared features added as regressors' if args.square_features else 'no'}",
             f"winsorize: {'yes, each feature clipped to its 1-99% range on each date' if args.winsorize else 'no'}",
             f"alpha:     predicted fwd_{args.horizon}d_ret (return units)"
             + ('' if args.stratified else f"; covariance = {args.horizon} x daily"),
             f"rebalance: every {args.rebalance_days} trading days",
             f"features:  {args.features} ({len(feature_cols)}"
             f"{' + ' + str(len(feature_cols)) + ' squares' if args.square_features else ''})",
             f"           {', '.join(feature_cols)}",
             f"gross:     {'fixed at' if args.stratified or not args.gross_cap_only else 'capped at'} "
             f"{args.gross_leverage} (long-short)",
             "turnover columns: per calendar month (sum over that month's rebalances)"]
    lines += [f"{k}: {v}" for k, v in config.items()]
    return '\n'.join(lines) + '\n'


def main(args):
    import wrds

    groups_sel = [g.strip() for g in args.features.split(',') if g.strip()]
    bad = set(groups_sel) - set(FEATURE_GROUPS)
    if bad:
        raise SystemExit(f"unknown feature group(s) {bad}; choose from {FEATURE_GROUPS}")
    if args.engine not in se.ENGINES:
        raise SystemExit(f"unknown engine {args.engine}; choose from {list(se.ENGINES)}")
    if args.stratified is not None and args.stratified < 2:
        raise SystemExit("--stratified needs at least 2 quantiles")
    if args.rebalance_days is None:
        args.rebalance_days = args.horizon

    target = f"fwd_{args.horizon}d_ret"
    first_form = (pd.Timestamp(args.start).to_period('M') - 1).to_timestamp()
    panel_start = (first_form - pd.Timedelta(days=args.train_lookback + 120)).strftime('%Y-%m-%d')

    conn = wrds.Connection(wrds_username=args.wrds_user)
    universe, membership = su.load_or_build_universe(conn, args.universe_size,
                                                     args.start, args.end, 'month')
    permnos = membership['permno'].unique()
    print(f"Universe {universe}: {membership['selection_date'].nunique()} monthly lists, "
          f"{len(permnos)} share classes")
    panel, groups = sd.build_daily_panel(
        conn, panel_start, args.end, permnos, horizons=[args.horizon],
        iv_days=args.iv_days, cache_tag=f"_{universe}")

    feature_cols = [c for g in groups_sel for c in groups[g]]
    if not feature_cols:
        raise SystemExit("no features selected (is the IV group empty?)")

    form_dates = rebalance_dates(panel['date'].unique(), args.start, args.end,
                                 args.rebalance_days)
    cache_key = (f"{engine_tag(args)}"
                 f"{'_sq' if args.square_features else ''}"
                 f"{'_win' if args.winsorize else ''}"
                 f"_a{mb._g(args.alpha)}_{'-'.join(groups_sel)}_h{args.horizon}"
                 f"_rb{args.rebalance_days}_lb{args.train_lookback}_{universe}"
                 f"_{args.start}_{args.end}")
    al = build_alphas(panel, feature_cols, membership, form_dates, args.engine, target,
                      dict(alpha=args.alpha, lookback_days=args.train_lookback,
                           square=args.square_features, winsorize=args.winsorize,
                           n_components=args.pcr_components,
                           gb_trees=args.gb_trees, gb_learning_rate=args.gb_learning_rate,
                           gb_depth=args.gb_depth, gb_min_leaf=args.gb_min_leaf,
                           gb_subsample=args.gb_subsample,
                           ic_t_min=args.ic_t_min, cluster_corr=args.cluster_corr),
                      cache_key, overwrite=args.overwrite_signals)
    sig_text = signal_report(al, target)
    print(sig_text)
    del panel

    config = dict(long_only=args.long_only, risk_aversion=args.risk_aversion,
                  gross_leverage=args.gross_leverage, max_position=args.max_position,
                  l2_penalty=args.l2_penalty, pca_cov=not args.empirical_cov,
                  n_factors=args.n_factors, lookback_days=args.lookback,
                  turnover_penalty=args.turnover_penalty, max_turnover=args.max_turnover,
                  turnover_first_period=args.turnover_first_period)
    if args.stratified:          # only these affect the stratified book
        config = dict(long_only=args.long_only, gross_leverage=args.gross_leverage,
                      stratified=args.stratified)
    results = wf.run_walk_forward(al[['permno', 'form_date', 'alpha']], conn,
                                  horizon=args.horizon, trade_end=args.end,
                                  cost_bps=args.cost, verbose=args.verbose,
                                  print_every=args.print_every,
                                  fixed_gross=not args.gross_cap_only, **config)
    conn.close()

    label = (f"{'gbm' if args.engine == 'gradientboosting' else engine_tag(args)}"
             f"{'+sq' if args.square_features else ''}"
             f"{'+win' if args.winsorize else ''} "
             f"{'+'.join(groups_sel)} h{args.horizon}"
             f"{f' strat{args.stratified}' if args.stratified else ''}")
    results_dict = {label: results['summary']}
    gross = pd.Series(results['summary']['gross'])

    # The Week 12 reporter counts one rebalance per month; give it monthly sums
    mb.turnover_by_holding_month = wf.monthly_turnover
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"\ngross leverage sum|w|: mean {gross.mean():.2f}  min {gross.min():.2f}  "
              f"max {gross.max():.2f}  ({'cap' if args.gross_cap_only else 'fixed'} "
              f"{args.gross_leverage})")
        if not args.stratified:
            ge = pd.Series(results['summary']['gamma_eff'])
            print(f"effective risk aversion: mean {ge.mean():.3g}  min {ge.min():.3g}  "
                  f"max {ge.max():.3g}  (--risk-aversion {args.risk_aversion})")
        names = results['summary']['returns_ts']['n_names']
        print(f"names held per day:    mean {names.mean():.1f}  min {names.min()}  "
              f"max {names.max()}  (|w_i| > 1e-4 x gross; also the Avg Names column)")
        mb.print_performance_summary(results_dict, long_only=results['long_only'])
    sys.stdout.write(buf.getvalue())

    stem = report_stem(args, config, groups_sel)
    report = '' if args.no_report else (args.report or stem + '.txt')
    if report:
        with open(report, 'w') as f:
            f.write(report_header(args, config, feature_cols, universe))
            f.write('\n' + sig_text)
            f.write(buf.getvalue())
        print(f"Saved report to '{report}'")
    plot_path = (report[:-4] if report.endswith('.txt') else report) + '.png' \
        if report else stem + '.png'
    mb.plot_performance(results_dict, path=plot_path)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(
        description="Walk-forward MVO on predicted returns from fundamental / "
                    "price-volume / implied-vol signals")
    p.add_argument('--start', default='2000-01-01', help="first day of the trading period")
    p.add_argument('--end', default='2005-12-31', help="last day of the trading period")
    p.add_argument('--cost', type=float, default=0.0,
                   help="trading cost in bps per dollar traded (default 0)")
    p.add_argument('--wrds-user', default='cpehlivanian', help="WRDS username")

    s = p.add_argument_group('signals')
    s.add_argument('--universe-size', type=int, default=500,
                   help="top N companies by market cap, reselected monthly (default 500)")
    s.add_argument('--features', default='fund,pv,iv',
                   help="feature groups, comma separated: fund, pv, iv (default all)")
    s.add_argument('--engine', default='ols',
                   help=f"signal engine: {', '.join(se.ENGINES)} (default ols)")
    s.add_argument('--alpha', type=float, default=0.1,
                   help="regularization for ridge / lasso (default 0.1)")
    s.add_argument('--horizon', type=int, default=5,
                   help="predict the n-day forward return fwd_{n}d_ret (default 5)")
    s.add_argument('--rebalance-days', type=int, default=None,
                   help="trading days between rebalances (default: the horizon)")
    s.add_argument('--pcr-components', type=int, default=10,
                   help="with --engine pcr: number of principal components of the "
                        "features used in the regression (default 10)")
    s.add_argument('--ic-t-min', type=float, default=3.0,
                   help="with --engine ic_screen: keep features with Newey-West |t| of "
                        "mean IC at least this (default 3)")
    s.add_argument('--cluster-corr', type=float, default=0.7,
                   help="with --engine cluster: cluster features whose |rank corr| is at "
                        "least this (default 0.7)")
    s.add_argument('--gb-trees', type=int, default=200,
                   help="with --engine gradientboosting: boosting rounds (default 200)")
    s.add_argument('--gb-learning-rate', type=float, default=0.05,
                   help="with --engine gradientboosting: shrinkage per tree (default 0.05)")
    s.add_argument('--gb-depth', type=int, default=3,
                   help="with --engine gradientboosting: tree depth (default 3)")
    s.add_argument('--gb-min-leaf', type=int, default=500,
                   help="with --engine gradientboosting: min training rows per leaf (default 500)")
    s.add_argument('--gb-subsample', type=float, default=0.5,
                   help="with --engine gradientboosting: fraction of rows per tree (default 0.5)")
    s.add_argument('--square-features', action='store_true',
                   help="add the square of every (standardized) feature as a regressor, "
                        "doubling the number of features")
    s.add_argument('--winsorize', action='store_true',
                   help="clip each feature to its 1-99%% cross-sectional range on each "
                        "date before standardizing (and squaring)")
    s.add_argument('--train-lookback', type=int, default=365,
                   help="training window in calendar days (default 365)")
    s.add_argument('--iv-days', type=int, default=30,
                   help="OptionMetrics surface maturity: 30, 60, 91, ... (default 30)")

    o = p.add_argument_group('portfolio (Week 12 optimizer)')
    o.add_argument('--stratified', type=int, nargs='?', const=5, default=None, metavar='Q',
                   help="stratified book instead of MVO: rank alpha into Q quantiles "
                        "(default 5), equal weight long the top and short the bottom, "
                        "each leg gross-leverage/2 (long only: top quantile, sum w = 1). "
                        "Ignores the covariance, risk aversion, l2, max position and "
                        "turnover options")
    o.add_argument('--long-only', action='store_true')
    o.add_argument('--risk-aversion', type=float, default=5.0,
                   help="gamma in alpha'w - (gamma/2) w'Sigma_h w (default 5)")
    o.add_argument('--gross-leverage', type=float, default=1.0,
                   help="sum|w| of the long-short book (default 1.0: 50%% long, 50%% short)")
    o.add_argument('--gross-cap-only', action='store_true',
                   help="treat --gross-leverage as a cap only (old behaviour); by default "
                        "the book is scaled up to it, lowering gamma when needed")
    o.add_argument('--max-position', type=float, default=2.0,
                   help="cap on |w_i| (default 2.0, i.e. off at gross 1)")
    o.add_argument('--l2-penalty', type=float, default=0.025,
                   help="concentration penalty l2 * sum w_i^2 (default 0.025; 0 = off)")
    o.add_argument('--empirical-cov', action='store_true')
    o.add_argument('--cov-factors', '--n-factors', dest='n_factors', type=int, default=50,
                   help="number of factors k in the two-stage PCA covariance (default 50)")
    o.add_argument('--lookback', type=int, default=252,
                   help="covariance lookback in calendar days (default 252)")
    o.add_argument('--turnover-penalty', type=float, default=0.0,
                   help="kappa per unit traded, in return units (e.g. 0.001 = 10 bp)")
    o.add_argument('--max-turnover', type=float, default=None,
                   help="TO = (1/2) sum|w - w0| <= T per rebalance (default none)")
    o.add_argument('--turnover-first-period', action='store_true')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--overwrite-signals', action='store_true',
                   help="recompute the forecasts and overwrite their cache (default: reuse the cache)")
    p.add_argument('--print-every', type=int, default=50,
                   help="MVO progress line every N rebalances (1: every rebalance; default 50)")
    p.add_argument('--report', default=None, help="report file (default: built from parameters)")
    p.add_argument('--no-report', action='store_true')

    main(p.parse_args())
