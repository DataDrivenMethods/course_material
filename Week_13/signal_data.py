"""
signal_data.py

Daily feature panel for signal_mvo_backtest.py, from WRDS, for the
stocks in the universe (signal_universe.py). Signal engines
(signal_engines.py) read this panel.

Adapted from IEORE4733_2026/Notes/Week_13/daily_fundamental_signals_optimized.py.

    fundamentals    comp.fundq              quarterly, used from rdq + 1 day
    link            crsp.ccmxpf_linktable   gvkey -> permno
    price/volume    crsp.dsf                daily returns, price, volume, shares
    implied vol     optionm.vsurfd{year}    30-day standardized vol surface

The panel has one row per (permno, trading day) with three feature groups:

    fund   quarterly ratios (roa, book_to_market, accruals, growth, log size, ...)
    pv     daily price-volume (momentum, dollar volume, realized vol, abnormal
           volume, share turnover, Amihud illiquidity, log market cap)
    iv     iv_atm, iv_25d_put, iv_25d_call, skew = iv_25d_put - iv_atm

plus forward-return targets fwd_{h}d_ret (computed on load for any horizon).
The panel is cached under ./cache.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
CACHE_DIR = 'cache'


# ──────────────────────────────────────────────────────────────────────
# Compustat fields and derived features
# ──────────────────────────────────────────────────────────────────────

COMPUSTAT_FACTORS = [
    'niq', 'ibq', 'oiadpq', 'oibdpq',            # profitability
    'atq', 'saleq', 'revtq',                     # size
    'ltq', 'dlttq', 'dlcq', 'seqq', 'ceqq',      # leverage
    'actq', 'lctq', 'cheq', 'rectq', 'invtq',    # liquidity
    'oancfy', 'capxy',                           # cash flow (YTD)
    'ppentq', 'intanq',                          # investment
    'cshoq', 'prccq', 'dvpq',                    # valuation
    'cogsq', 'xsgaq', 'xrdq', 'dpq',             # efficiency
    'txpq', 'txtq', 'xintq',                     # quality
]

LOG_SCALE_COLS = ['atq', 'saleq', 'revtq', 'ltq', 'cheq', 'ppentq']

QUARTERLY_FEATURES = [
    'roa', 'roe', 'profit_margin', 'gross_margin',
    'book_to_market', 'ep_ratio',
    'debt_to_assets', 'debt_to_equity',
    'current_ratio', 'cash_ratio',
    'asset_turnover', 'inventory_turnover',
    'ocf_to_assets', 'fcf_to_assets', 'cfp_ratio',
    'capex_to_assets',
    'div_yield',
    'interest_coverage', 'net_debt_to_equity',
    'accruals',
    'sga_to_sales',
    'rd_to_assets', 'rd_to_sales',
    'asset_growth', 'sales_growth', 'earnings_growth',
    'log_atq', 'log_saleq', 'log_revtq', 'log_ltq', 'log_cheq', 'log_ppentq',
]

IV_FEATURES = ['iv_atm', 'iv_25d_put', 'iv_25d_call', 'skew']

_LAG_WINDOWS = [1, 2, 5, 10, 20, 30]


# ──────────────────────────────────────────────────────────────────────
# Caching helpers
# ──────────────────────────────────────────────────────────────────────

def cache_path(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, name)


def _numpy_dtypes(df):
    """Nullable extension dtypes (from wrds) -> numpy dtypes."""
    df = df.copy()
    for col in df.columns:
        if isinstance(df[col].dtype, pd.StringDtype):
            df[col] = df[col].astype(object)
        elif hasattr(df[col].dtype, 'numpy_dtype'):
            df[col] = df[col].astype(float if df[col].isna().any()
                                     else df[col].dtype.numpy_dtype)
    return df


# ──────────────────────────────────────────────────────────────────────
# WRDS fetches
# ──────────────────────────────────────────────────────────────────────

def fetch_ccm_link(conn, permnos):
    """gvkey <-> permno. linkprim J keeps secondary share classes (BRK, VIA,
    CMCSK, ...), which signal_universe.py includes."""
    permnos_sql = ', '.join(str(int(p)) for p in permnos)
    df = conn.raw_sql(f"""
        SELECT gvkey, lpermno AS permno, linkdt, linkenddt
        FROM crsp.ccmxpf_linktable
        WHERE linktype IN ('LU', 'LC')
          AND linkprim IN ('P', 'C', 'J')
          AND lpermno IN ({permnos_sql})
    """, date_cols=['linkdt', 'linkenddt'])
    df['linkenddt'] = df['linkenddt'].fillna(pd.Timestamp('today'))
    df['permno'] = df['permno'].astype(int)
    return df


def fetch_fundamentals(conn, start_date, end_date, gvkeys):
    """Quarterly fundamentals with rdq (report date) for point-in-time use.
    Two extra years so ratios and YoY growth exist from start_date."""
    ext_start = (pd.Timestamp(start_date) - pd.DateOffset(years=2)).strftime('%Y-%m-%d')
    gvkeys_sql = "', '".join(str(g) for g in gvkeys)
    df = conn.raw_sql(f"""
        SELECT gvkey, datadate, fyearq, fqtr, rdq, {', '.join(COMPUSTAT_FACTORS)}
        FROM comp.fundq
        WHERE datafmt = 'STD' AND popsrc = 'D' AND consol = 'C'
          AND datadate BETWEEN '{ext_start}' AND '{end_date}'
          AND gvkey IN ('{gvkeys_sql}')
    """, date_cols=['datadate', 'rdq'])
    return df.dropna(subset=['rdq'])


def fetch_daily_crsp(conn, start_date, end_date, permnos):
    """Daily returns, price, volume and shares. Share codes 10-12: 12 is
    foreign-incorporated common stock (SLB, UBS, RY, ...), which
    signal_universe.py includes."""
    permnos_sql = ', '.join(str(int(p)) for p in permnos)
    df = conn.raw_sql(f"""
        SELECT a.permno, a.date, a.ret, abs(a.prc) AS prc, a.shrout, a.vol
        FROM crsp.dsf AS a
        JOIN crsp.msenames AS b
          ON a.permno = b.permno AND b.namedt <= a.date AND a.date <= b.nameendt
        WHERE a.date BETWEEN '{start_date}' AND '{end_date}'
          AND b.shrcd BETWEEN 10 AND 12
          AND b.exchcd BETWEEN 1 AND 3
          AND a.ret IS NOT NULL
          AND a.permno IN ({permnos_sql})
    """, date_cols=['date'])
    df = _numpy_dtypes(df)
    df['permno'] = df['permno'].astype(int)
    df = df.drop_duplicates(['permno', 'date'])
    df['me'] = df['prc'] * df['shrout'] / 1000          # market cap, $M
    return df


def fetch_option_iv(conn, start_date, end_date, permnos, days_target=30):
    """Implied vols from the OptionMetrics standardized surface.

    iv_atm      50-delta call
    iv_25d_put  -25-delta put
    iv_25d_call 25-delta call
    skew        iv_25d_put - iv_atm
    """
    print("Fetching OptionMetrics implied vols ...")
    link = conn.raw_sql("""
        SELECT DISTINCT a.secid, b.permno
        FROM optionm.secnmd AS a
        JOIN crsp.msenames AS b ON a.cusip = b.ncusip
        WHERE b.shrcd BETWEEN 10 AND 12
    """)
    link['permno'] = link['permno'].astype(int)
    link['secid'] = link['secid'].astype(int)
    link = link[link['permno'].isin(permnos)].drop_duplicates('permno')
    print(f"  Linked {len(link)} securities to CRSP permnos")
    if len(link) == 0:
        return pd.DataFrame(columns=['permno', 'date'] + IV_FEATURES)

    secids_sql = ', '.join(str(s) for s in link['secid'].unique())
    # The surface starts in 1996: query only the year tables that exist
    have = set(conn.raw_sql("""
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = 'optionm'
    """)['table_name'])
    wanted = range(pd.Timestamp(start_date).year, pd.Timestamp(end_date).year + 1)
    years = [y for y in wanted if f"vsurfd{y}" in have]
    missing = [y for y in wanted if f"vsurfd{y}" not in have]
    if missing:
        print(f"  No OptionMetrics surface for {missing[0]}-{missing[-1]}: IV features are missing there")
    if not years:
        return pd.DataFrame(columns=['permno', 'date'] + IV_FEATURES)
    union_sql = ' UNION ALL '.join(f"""
        SELECT secid, date, delta, impl_volatility, cp_flag
        FROM optionm.vsurfd{y}
        WHERE days = {int(days_target)} AND secid IN ({secids_sql})""" for y in years)
    df = conn.raw_sql(f"""
        SELECT secid, date,
               MAX(CASE WHEN cp_flag = 'C' AND delta = 50  THEN impl_volatility END) AS iv_atm,
               MAX(CASE WHEN cp_flag = 'P' AND delta = -25 THEN impl_volatility END) AS iv_25d_put,
               MAX(CASE WHEN cp_flag = 'C' AND delta = 25  THEN impl_volatility END) AS iv_25d_call
        FROM ({union_sql}) AS v
        WHERE date BETWEEN '{start_date}' AND '{end_date}'
        GROUP BY secid, date
    """, date_cols=['date'])
    for col in ['iv_atm', 'iv_25d_put', 'iv_25d_call']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['skew'] = df['iv_25d_put'] - df['iv_atm']
    df['secid'] = df['secid'].astype(int)
    df = df.merge(link, on='secid').drop(columns='secid')
    print(f"  Vol surface: {len(df):,} rows, {df['permno'].nunique()} stocks")
    return df


# ──────────────────────────────────────────────────────────────────────
# Feature construction
# ──────────────────────────────────────────────────────────────────────

def _safe_div(num, denom):
    return np.where((denom != 0) & denom.notna(), num / denom, np.nan)


def compute_derived_ratios(df):
    d = df.copy()
    d['roa'] = _safe_div(d['niq'], d['atq'])
    d['roe'] = _safe_div(d['niq'], d['seqq'])
    d['profit_margin'] = _safe_div(d['niq'], d['saleq'])
    d['gross_margin'] = _safe_div(d['saleq'] - d['cogsq'], d['saleq'])
    d['market_cap_q'] = d['prccq'] * d['cshoq']
    d['book_to_market'] = _safe_div(d['seqq'], d['market_cap_q'])
    d['ep_ratio'] = _safe_div(d['niq'], d['market_cap_q'])
    d['debt_to_assets'] = _safe_div(d['ltq'], d['atq'])
    d['debt_to_equity'] = _safe_div(d['ltq'], d['seqq'])
    d['current_ratio'] = _safe_div(d['actq'], d['lctq'])
    d['cash_ratio'] = _safe_div(d['cheq'], d['lctq'])
    d['asset_turnover'] = _safe_div(d['saleq'], d['atq'])
    d['inventory_turnover'] = _safe_div(d['cogsq'], d['invtq'])
    d['ocf_to_assets'] = _safe_div(d['oancfy'], d['atq'])
    d['fcf_to_assets'] = _safe_div(d['oancfy'] - d['capxy'], d['atq'])
    d['cfp_ratio'] = _safe_div(d['oancfy'], d['market_cap_q'])
    d['rd_to_assets'] = _safe_div(d['xrdq'], d['atq'])
    d['rd_to_sales'] = _safe_div(d['xrdq'], d['saleq'])
    d['capex_to_assets'] = _safe_div(d['capxy'], d['atq'])
    d['div_yield'] = _safe_div(d['dvpq'], d['prccq'])
    d['interest_coverage'] = _safe_div(d['oiadpq'], d['xintq'])
    d['net_debt_to_equity'] = _safe_div(d['dlttq'] + d['dlcq'] - d['cheq'], d['seqq'])
    d['accruals'] = _safe_div(d['niq'] - d['oancfy'], d['atq'])
    d['sga_to_sales'] = _safe_div(d['xsgaq'], d['saleq'])

    d = d.sort_values(['permno', 'datadate'])
    for col, name in [('atq', 'asset_growth'), ('saleq', 'sales_growth'),
                      ('niq', 'earnings_growth')]:
        lagged = d.groupby('permno')[col].shift(4)
        d[name] = _safe_div(d[col] - lagged, lagged.abs())

    for col in LOG_SCALE_COLS:
        d[f'log_{col}'] = np.log1p(d[col].clip(lower=0))

    return d.replace([np.inf, -np.inf], np.nan)


def compute_price_volume_features(panel):
    """Daily price-volume features. Returns (panel, list of new columns)."""
    panel = panel.sort_values(['permno', 'date']).reset_index(drop=True)
    new_cols = []

    panel['_log_ret'] = np.log1p(panel['ret'].clip(lower=-0.99))
    panel['_dvol'] = (panel['prc'] * panel['vol']).replace(0, np.nan)
    panel['_turnover'] = panel['vol'] / (panel['shrout'].replace(0, np.nan) * 1000)
    panel['_amihud'] = panel['ret'].abs() / panel['_dvol'] * 1e6
    g = panel.groupby('permno')

    for w in _LAG_WINDOWS:
        panel[f'mom_{w}d'] = np.expm1(
            g['_log_ret'].transform(lambda s, _w=w: s.rolling(_w, min_periods=_w).sum()))
        panel[f'log_dvol_{w}d'] = g['_dvol'].transform(
            lambda s, _w=w: np.log1p(s.rolling(_w, min_periods=1).mean()))
        new_cols += [f'mom_{w}d', f'log_dvol_{w}d']

    for w in [5, 10, 20, 30]:
        panel[f'rvol_{w}d'] = g['ret'].transform(
            lambda s, _w=w: s.rolling(_w, min_periods=max(_w // 2, 2)).std())
        new_cols.append(f'rvol_{w}d')

    vol_5 = g['vol'].transform(lambda s: s.rolling(5, min_periods=1).mean())
    vol_60 = g['vol'].transform(lambda s: s.rolling(60, min_periods=10).mean())
    panel['abnormal_vol'] = vol_5 / vol_60.replace(0, np.nan)
    new_cols.append('abnormal_vol')

    for w in [5, 20]:
        panel[f'turnover_{w}d'] = g['_turnover'].transform(
            lambda s, _w=w: s.rolling(_w, min_periods=max(_w // 2, 1)).mean())
        panel[f'amihud_{w}d'] = g['_amihud'].transform(
            lambda s, _w=w: s.rolling(_w, min_periods=max(_w // 2, 1)).mean())
        new_cols += [f'turnover_{w}d', f'amihud_{w}d']

    panel['log_market_cap'] = np.log1p(panel['me'].clip(lower=0))
    new_cols.append('log_market_cap')

    panel = panel.drop(columns=['_log_ret', '_dvol', '_turnover', '_amihud'])
    panel = panel.replace([np.inf, -np.inf], np.nan)
    return panel, new_cols


def add_forward_returns(panel, horizons):
    """fwd_{h}d_ret = compounded return over trading days t+1 .. t+h."""
    panel = panel.sort_values(['permno', 'date'])
    lr = np.log1p(panel['ret'].clip(lower=-0.99))
    g = lr.groupby(panel['permno'])
    for h in horizons:
        s = g.transform(lambda x, _h=h: x.rolling(_h, min_periods=_h).sum().shift(-_h))
        panel[f'fwd_{h}d_ret'] = np.expm1(s)
    return panel


# ──────────────────────────────────────────────────────────────────────
# Panel
# ──────────────────────────────────────────────────────────────────────

def build_daily_panel(conn, start_date, end_date, permnos, horizons=(5,),
                      iv_days=30, max_missing=0.40, cache_tag=''):
    """Daily (permno, date) panel with PIT fundamentals, price-volume and
    implied-vol features plus forward-return targets fwd_{h}d_ret.

    Fundamentals on date t are from the latest report with rdq < t.

    The cache holds the features and daily returns only; forward returns
    for the requested horizons are computed from them on load, so changing
    the horizon does not refetch from WRDS.

    Returns
    -------
    panel : DataFrame
    groups : dict  {'fund': [...], 'pv': [...], 'iv': [...]}
    """
    horizons = sorted(set(int(h) for h in horizons))
    tag = f"panel_{start_date}_{end_date}_iv{iv_days}{cache_tag}"
    path = cache_path(tag + '.pkl')
    # Older caches carry a forward-return tag: panel_{start}_{end}_fwd21_iv30...
    old = sorted(Path(CACHE_DIR).glob(f"panel_{start_date}_{end_date}_fwd*_iv{iv_days}{cache_tag}.pkl"))
    if not os.path.exists(path) and old:
        path = str(old[0])
    if os.path.exists(path):
        print(f"Loading cached panel {path}")
        panel, groups = pd.read_pickle(path)
        panel = panel.drop(columns=[c for c in panel.columns if c.startswith('fwd_')])
        return add_forward_returns(panel, horizons), groups

    print("Building daily panel from WRDS ...")
    permnos = sorted(int(p) for p in permnos)
    ccm = fetch_ccm_link(conn, permnos)
    fundamentals = fetch_fundamentals(conn, start_date, end_date, ccm['gvkey'].unique())
    daily = fetch_daily_crsp(conn, start_date, end_date, permnos)
    print(f"  Fundamentals : {len(fundamentals):,} quarterly records")
    print(f"  Daily CRSP   : {len(daily):,} rows")

    # Fundamentals -> permno, valid link on the report date
    fund = fundamentals.merge(ccm, on='gvkey')
    fund = fund[(fund['rdq'] >= fund['linkdt']) & (fund['rdq'] <= fund['linkenddt'])]
    fund = _numpy_dtypes(fund.drop(columns=['linkdt', 'linkenddt', 'gvkey']))
    fund = compute_derived_ratios(fund)

    fund_cols = [c for c in QUARTERLY_FEATURES if c in fund.columns]
    missing = fund[fund_cols].isna().mean()
    dropped = missing[missing >= max_missing].index.tolist()
    if dropped:
        print(f"  Dropping {len(dropped)} fundamental features with "
              f">{max_missing:.0%} missing: {', '.join(dropped)}")
    fund_cols = [c for c in fund_cols if c not in dropped]

    # Point in time: available the day after the report date
    fund['available_date'] = fund['rdq'] + pd.Timedelta(days=1)
    fund = (fund[['permno', 'available_date'] + fund_cols]
            .sort_values('available_date')
            .drop_duplicates(['permno', 'available_date'], keep='last'))

    panel = pd.merge_asof(daily.sort_values('date'), fund,
                          left_on='date', right_on='available_date',
                          by='permno', direction='backward')
    panel = panel.dropna(subset=['available_date'])

    iv_cols = []
    if iv_days:
        iv = fetch_option_iv(conn, start_date, end_date,
                             panel['permno'].unique().tolist(), days_target=iv_days)
        if len(iv):
            panel = panel.merge(iv, on=['permno', 'date'], how='left')
            iv_cols = list(IV_FEATURES)
            print(f"  IV matched: {panel['iv_atm'].notna().sum():,} / {len(panel):,} rows")

    print("Computing price-volume features ...")
    panel, pv_cols = compute_price_volume_features(panel)
    groups = {'fund': fund_cols, 'pv': pv_cols, 'iv': iv_cols}
    print(f"  Panel: {len(panel):,} rows | {panel['permno'].nunique()} stocks | "
          f"{panel['date'].nunique()} days | features: "
          f"{len(fund_cols)} fund, {len(pv_cols)} pv, {len(iv_cols)} iv")

    pd.to_pickle((panel, groups), path)
    print(f"Saved {path}")
    return add_forward_returns(panel, horizons), groups
