"""
NYSE closing-auction imbalance signal.

From 15:50 ET until the 16:00 closing cross, NYSE publishes MsgType 105
Imbalance messages describing the on-close (MOC / LOC / Closing Offset) book.
This module turns the raw NYSE Integrated Binary Feed (IBF) text files into
a signal and evaluates three trades:

  1. Intraday ride-with   enter at 15:50 in the direction of the imbalance,
                          exit at the closing cross.
  2. Overnight offset     provide liquidity at the cross (take the side
                          opposite the imbalance), exit 09:45 next morning.
  3. Overnight + SPY      trade 2 with its net notional hedged in SPY.

Signal and regression

    s_i = signed_qty_i(15:50) / total_vol_i
    r_i = close_px_i / reference_price_i(15:50) - 1
    r_i = alpha + beta s_i + e_i

IC = sign(beta) sqrt(R^2), and the Fundamental Law gives IR ~ IC sqrt(BR).

Data
  EQY_US_NYSE_IBF_{partition}_{YYYYMMDD}.gz in the same directory. Each line
  is one feed message, comma separated, field 1 = MsgType. The symbol
  universe is split across partitions; this example ships all 14
  partitions for 2026-07-01 from NYSE's free samples
  (ftp.nyse.com/Historical Data Samples/TAQ NYSE INTEGRATED FEED/).
  Partitions 1-9 hold the NYSE-listed names (about 2,850 symbols) and carry
  the imbalance messages; partitions 10-14 hold names NYSE trades without
  running their auctions and contribute nothing here.

  Message types used (TAQ Pillar client spec):
    105  Imbalance            (24 fields, spec section 10)
    111  Cross Trade          price idx 6, volume idx 7, cross_type idx 8
                              cross_type '6' = NYSE closing auction print
    103  Order Execution      volume idx 8
    104  Partial Execution    volume idx 8
    110  Non-Displayed Trade  volume idx 7

  Trades 2 and 3 also need next-morning NBBO quotes and the SPY close from
  WRDS TAQ (taqm_YYYY.nbbom_YYYYMMDD and ctm_YYYYMMDD). Without WRDS access
  they are skipped.

Parsing all 14 files (about 6 GB) takes about 2.5 min and 1.2 GB of
memory, of which about 1.5 min is partitions 10-14. load_day(cache=True) saves the
extracted tables to ibf_cache_YYYYMMDD.pkl and reuses them; the default is
to re-parse every time and write nothing.

Usage
    python closing_imbalance.py                    # full analysis
    python closing_imbalance.py --no-wrds          # skip the overnight trades
    import closing_imbalance as ci                 # see the notebook
"""

from __future__ import annotations

import argparse
import gzip
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent

DATE = '20260701'                    # trade date shipped with the example
DOLLAR_IMBALANCE_THRESHOLD = 500_000
DOLLAR_PER_NAME = 100_000
SLIP_BPS = 5                         # intraday entry slippage
SNAPSHOT = '15:50:00'
EXIT_TIME = '09:45:00'

IBF_COLS = [
    'msg_type', 'seq_num', 'source_time',
    'symbol', 'symbol_seq_num',
    'reference_price', 'paired_qty', 'total_imbalance_qty',
    'market_imbalance_qty', 'auction_time', 'auction_type',
    'imbalance_side', 'cont_book_clearing_price',
    'auction_interest_clearing_price', 'ssr_filing_price',
    'indicative_match_price', 'upper_collar', 'lower_collar',
    'auction_status', 'freeze_status', 'num_extensions',
    'unpaired_qty', 'unpaired_side', 'significant_imbalance',
]
NUMERIC_105 = ['reference_price', 'paired_qty', 'total_imbalance_qty',
               'market_imbalance_qty', 'cont_book_clearing_price',
               'auction_interest_clearing_price', 'indicative_match_price',
               'unpaired_qty']

AUCTION_TYPES = {
    'O': 'early opening', 'M': 'core opening', 'H': 'reopening (halt)',
    'R': 'regulatory', 'C': 'closing', 'P': 'extreme closing',
}
CROSS_TYPE_CLOSING = '6'

_FNAME_RE = re.compile(r'EQY_US_NYSE_IBF_(?P<partition>\d+)_(?P<date>\d{8})\.gz$')


# =============================================================================
# 1. Parsing the feed
# =============================================================================

def find_ibf_files(directory: Path = HERE, date: str = DATE) -> list[Path]:
    """IBF partition files for `date` in `directory`, sorted by partition."""
    files = [p for p in Path(directory).glob(f'EQY_US_NYSE_IBF_*_{date}.gz')
             if _FNAME_RE.search(p.name)]
    return sorted(files, key=lambda p: int(_FNAME_RE.search(p.name)['partition']))


def parse_ibf_file(path: Path):
    """One streaming pass over a gz partition file.

    Returns
      imb_rows  list of MsgType 105 rows (lists of strings)
      closes    {symbol: (close_px, close_vol, close_time)} from the closing cross
      day_vol   {symbol: NYSE day volume} summed over 103 / 104 / 110 / 111
    Nothing else is kept, so memory stays small.
    """
    imb_rows: list[list[str]] = []
    closes: dict[str, tuple] = {}
    day_vol: dict[str, int] = defaultdict(int)

    with gzip.open(path, 'rt', newline='') as f:
        for line in f:
            head = line[:4]
            if head == '105,':
                imb_rows.append(line.rstrip('\n').split(','))
            elif head == '111,':
                row = line.rstrip('\n').split(',')
                try:
                    v = int(row[7])
                    day_vol[row[3]] += v
                    if len(row) > 8 and row[8] == CROSS_TYPE_CLOSING:
                        closes[row[3]] = (float(row[6]), v, row[2])
                except (ValueError, IndexError):
                    pass
            elif head in ('103,', '104,'):
                row = line.rstrip('\n').split(',')
                try:
                    day_vol[row[3]] += int(row[8])
                except (ValueError, IndexError):
                    pass
            elif head == '110,':
                row = line.rstrip('\n').split(',')
                try:
                    day_vol[row[3]] += int(row[7])
                except (ValueError, IndexError):
                    pass
    return imb_rows, closes, day_vol


def _tidy_105(imb: pd.DataFrame) -> pd.DataFrame:
    """Numeric types plus the two derived columns
         signed_qty       = sign(side) * total_imbalance_qty   (B = +1, S = -1)
         dollar_imbalance = signed_qty * reference_price"""
    for c in NUMERIC_105:
        imb[c] = pd.to_numeric(imb[c], errors='coerce')
    imb['imbalance_side'] = imb['imbalance_side'].astype(str).str.strip()
    imb['auction_type'] = imb['auction_type'].astype(str).str.strip()
    sign = imb['imbalance_side'].map({'B': 1, 'S': -1}).fillna(0)
    imb['signed_qty'] = sign * imb['total_imbalance_qty']
    imb['dollar_imbalance'] = imb['signed_qty'] * imb['reference_price']
    return imb


def parse_day(files: list[Path], verbose: bool = True):
    """Parse every partition file into (imb, daily).

    imb    one row per MsgType 105 message (all auction types)
    daily  one row per symbol: close_px, close_vol, close_time, total_vol
    """
    imbs, dailies = [], []
    for p in files:
        t0 = time.time()
        rows, closes, vol = parse_ibf_file(p)
        part = int(_FNAME_RE.search(p.name)['partition'])
        imb = pd.DataFrame(rows, columns=IBF_COLS)
        imb.insert(0, 'partition', part)
        daily = (pd.DataFrame([(s, *c) for s, c in closes.items()],
                              columns=['symbol', 'close_px', 'close_vol', 'close_time'])
                 .merge(pd.DataFrame(list(vol.items()), columns=['symbol', 'total_vol']),
                        on='symbol', how='outer'))
        imbs.append(imb)
        dailies.append(daily)
        if verbose:
            print(f'  {p.name}: {len(imb):>9,} imbalance msgs  '
                  f'{len(daily):>5,} symbols  {time.time() - t0:5.1f}s')

    imb = _tidy_105(pd.concat(imbs, ignore_index=True))
    # A symbol normally lives in one partition; combine defensively.
    # Partitions without NYSE-listed names have no closing cross; leaving
    # their all-NA close columns out keeps the dtypes clean.
    dailies = [d for d in dailies if d['close_px'].notna().any()] or dailies
    daily = (pd.concat(dailies, ignore_index=True)
             .groupby('symbol', as_index=False)
             .agg(close_px=('close_px', 'first'), close_vol=('close_vol', 'first'),
                  close_time=('close_time', 'first'), total_vol=('total_vol', 'sum')))
    return imb, daily


def load_day(directory: Path = HERE, date: str = DATE, cache: bool = False,
             verbose: bool = True):
    """(imb, daily) for `date`, parsed from the gz files in `directory`.

    Parsing takes about 2.5 min. With cache=True the result is saved to
    ibf_cache_<date>.pkl on the first call and read from there afterwards
    (rebuilt if the set of gz files changes)."""
    directory = Path(directory)
    files = find_ibf_files(directory, date)
    cache_path = directory / f'ibf_cache_{date}.pkl'
    names = [p.name for p in files]

    if cache and cache_path.exists():
        obj = pd.read_pickle(cache_path)
        if obj.get('files') == names or not files:
            if verbose:
                print(f'Loaded {cache_path.name} ({len(obj["files"])} partition files)')
            return obj['imb'], obj['daily']

    if not files:
        raise FileNotFoundError(f'No EQY_US_NYSE_IBF_*_{date}.gz files in {directory}')
    if verbose:
        print(f'Parsing {len(files)} IBF files for {date} (about 6 s per 250 MB) ...')
    imb, daily = parse_day(files, verbose=verbose)
    if cache:
        pd.to_pickle({'files': names, 'imb': imb, 'daily': daily}, cache_path)
        if verbose:
            print(f'Saved {cache_path.name} ({cache_path.stat().st_size / 1e6:.1f} MB)')
    return imb, daily


# =============================================================================
# 2. Snapshot, signal, regression
# =============================================================================

def closing_messages(imb: pd.DataFrame) -> pd.DataFrame:
    """Closing-auction messages (auction_type 'C'), sorted by symbol and time.
    Filtering on time alone is not enough: regulatory imbalance messages
    (auction_type 'R') are also published inside the 15:50-16:00 window."""
    return (imb[imb['auction_type'] == 'C']
            .sort_values(['symbol', 'source_time'])
            .reset_index(drop=True))


def snapshot(closing: pd.DataFrame, hhmmss: str = SNAPSHOT) -> pd.DataFrame:
    """First closing-auction message per symbol at or after hhmmss."""
    return (closing[closing['source_time'] >= hhmmss]
            .groupby('symbol', as_index=False).first())


def symbol_trajectory(closing: pd.DataFrame, sym: str) -> pd.DataFrame:
    cols = ['source_time', 'reference_price', 'paired_qty', 'total_imbalance_qty',
            'imbalance_side', 'signed_qty', 'dollar_imbalance',
            'cont_book_clearing_price', 'indicative_match_price']
    return closing.loc[closing['symbol'] == sym, cols].reset_index(drop=True)


def signal_dataset(snap: pd.DataFrame, daily: pd.DataFrame,
                   threshold: float = DOLLAR_IMBALANCE_THRESHOLD) -> pd.DataFrame:
    """Join snapshot to the close, keep |dollar imbalance| > threshold, add
         ret_to_close   = close_px / reference_price - 1
         imbalance_frac = signed_qty / total_vol           (the signal s_i)"""
    ds = snap[snap['dollar_imbalance'].abs() > threshold].merge(daily, on='symbol')
    ds = ds[(ds['close_px'] > 0) & (ds['reference_price'] > 0)
            & (ds['total_vol'] > 0)].copy()
    ds['ret_to_close'] = ds['close_px'] / ds['reference_price'] - 1
    ds['imbalance_frac'] = ds['signed_qty'] / ds['total_vol']
    return ds.dropna(subset=['ret_to_close', 'imbalance_frac']).reset_index(drop=True)


def fit_signal(ds: pd.DataFrame, y: str = 'ret_to_close', x: str = 'imbalance_frac'):
    """Cross-sectional OLS  y = alpha + beta x + e."""
    return sm.OLS(ds[y], sm.add_constant(ds[x])).fit()


def information_ratio(res, breadth: float = 252, x: str = 'imbalance_frac') -> dict:
    """Fundamental Law: IC = sign(beta) sqrt(R^2) and IR ~ IC sqrt(BR).
    With one day of data, BR = 252 treats each day as one independent bet."""
    ic = float(np.sign(res.params[x]) * np.sqrt(max(res.rsquared, 0.0)))
    return {'IC': ic, 'BR': breadth, 'IR': ic * np.sqrt(breadth)}


def r2_by_snapshot(closing: pd.DataFrame, daily: pd.DataFrame,
                   times=None, threshold: float = DOLLAR_IMBALANCE_THRESHOLD):
    """Refit the regression with the snapshot taken at each time in `times`
    (default 15:50, 15:51, ..., 15:59). The return is always measured from
    that snapshot's reference price to the close."""
    times = times or [f'15:{m}:00' for m in range(50, 60)]
    out = []
    for t in times:
        ds = signal_dataset(snapshot(closing, t), daily, threshold)
        if len(ds) < 10:
            continue
        res = fit_signal(ds)
        out.append({'time': t[:5], 'n': len(ds), 'beta': res.params['imbalance_frac'],
                    't_beta': res.tvalues['imbalance_frac'], 'R2': res.rsquared,
                    'IC': information_ratio(res)['IC']})
    return pd.DataFrame(out)


# =============================================================================
# 3. Strategies
# =============================================================================

def pl_summary(df: pd.DataFrame, pl: str = 'pl', notional: str = 'notional') -> dict:
    return {
        'n_names': len(df),
        'gross_notional': float(df[notional].sum()),
        'net_pl': float(df[pl].sum()),
        'mean_pl': float(df[pl].mean()),
        'median_pl': float(df[pl].median()),
        'hit_rate': float((df[pl] > 0).mean()),
        'pl_bp': float(1e4 * df[pl].sum() / df[notional].sum()),
    }


def format_summary(*named: tuple[str, dict]) -> pd.DataFrame:
    """Side-by-side table of pl_summary dicts, e.g.
    format_summary(('intraday', d1), ('overnight', d2))."""
    def fmt(k, v):
        if k == 'n_names':
            return f'{v:,}'
        if k == 'hit_rate':
            return f'{v:.1%}'
        if k == 'pl_bp':
            return f'{v:+.1f}'
        return f'{v:+,.0f}' if k.endswith('pl') else f'{v:,.0f}'
    return pd.DataFrame({name: {k: fmt(k, v) for k, v in d.items()} for name, d in named})


def intraday_strategy(ds: pd.DataFrame, dollar_per_name: float = DOLLAR_PER_NAME,
                      slip_bps: float = SLIP_BPS) -> pd.DataFrame:
    """Ride with the imbalance from 15:50 to the close.
         side   = sign(signed_qty)
         fill   = reference_price (1 + side slip)      adverse slippage
         shares = side round(dollar_per_name / fill)
         pl     = shares (close_px - fill)"""
    out = ds.copy()
    slip = slip_bps / 1e4
    out['side'] = np.sign(out['signed_qty']).astype(int)
    out['fill_px'] = out['reference_price'] * (1 + out['side'] * slip)
    out['shares'] = out['side'] * (dollar_per_name / out['fill_px']).round().astype(int)
    out['notional'] = out['shares'].abs() * out['fill_px']
    out['pl'] = out['shares'] * (out['close_px'] - out['fill_px'])
    return out


def overnight_strategy(ds: pd.DataFrame, exits: pd.DataFrame,
                       dollar_per_name: float = DOLLAR_PER_NAME) -> pd.DataFrame:
    """Provide liquidity at the cross and hold overnight.
         side   = -sign(signed_qty)                    offset the imbalance
         shares = side round(dollar_per_name / close_px)
         pl     = shares (exit_px - close_px)          exit_px = 09:45 NBBO mid"""
    out = ds.merge(exits[['symbol', 'exit_px']], on='symbol', how='inner')
    out['side'] = -np.sign(out['signed_qty']).astype(int)
    out['shares'] = out['side'] * (dollar_per_name / out['close_px']).round().astype(int)
    out['notional'] = out['shares'].abs() * out['close_px']
    out['pl'] = out['shares'] * (out['exit_px'] - out['close_px'])
    out['overnight_ret'] = out['exit_px'] / out['close_px'] - 1
    return out


def spy_hedge(book: pd.DataFrame, spy_close: float, spy_exit: float) -> dict:
    """Hedge the overnight book's net notional with SPY (beta = 1 for all)."""
    net = float((book['side'] * book['notional']).sum())
    shares = -int(round(net / spy_close))
    spy_pl = shares * (spy_exit - spy_close)
    stock_pl = float(book['pl'].sum())
    gross = float(book['notional'].sum()) + abs(shares) * spy_close
    return {'net_notional': net, 'spy_shares': shares, 'spy_ret': spy_exit / spy_close - 1,
            'spy_pl': spy_pl, 'stock_pl': stock_pl, 'hedged_pl': stock_pl + spy_pl,
            'gross_notional': gross, 'hedged_pl_bp': 1e4 * (stock_pl + spy_pl) / gross}


# =============================================================================
# 4. WRDS (next-morning exit prices, SPY close)
# =============================================================================

def next_trading_date(date: str) -> str:
    """Next weekday (no holiday calendar; fine for 2026-07-01 -> 07-02)."""
    d = pd.Timestamp(date) + pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d.strftime('%Y%m%d')


def wrds_connect(username: str | None = None):
    """WRDS connection. Username from the argument or $WRDS_USERNAME."""
    import wrds
    return wrds.Connection(wrds_username=username or os.environ.get('WRDS_USERNAME'))


def fetch_exit_mids(conn, symbols, next_date: str, at: str = EXIT_TIME) -> pd.DataFrame:
    """First NBBO midpoint at or after `at` on next_date per symbol.
    Tickers with suffixes (preferreds, class shares) are skipped."""
    syms = sorted({s for s in symbols if s.isalpha()})
    q = f"""
      SELECT DISTINCT ON (sym_root) sym_root AS symbol,
             (best_bid + best_ask) / 2.0 AS exit_px, time_m AS exit_time
      FROM   taqm_{next_date[:4]}.nbbom_{next_date}
      WHERE  sym_root IN ({",".join(f"'{s}'" for s in syms)})
        AND  (sym_suffix IS NULL OR sym_suffix = '')
        AND  best_bid > 0 AND best_ask > best_bid
        AND  time_m >= TIME '{at}'
      ORDER BY sym_root, time_m, time_m_nano
    """
    return conn.raw_sql(q)


def fetch_spy_close(conn, date: str) -> float:
    """SPY official close: first NYSE Arca (ex 'P') print with condition 'M'
    (market center official close) just after 16:00."""
    q = f"""
      SELECT price FROM taqm_{date[:4]}.ctm_{date}
      WHERE  sym_root = 'SPY' AND (sym_suffix IS NULL OR sym_suffix = '')
        AND  ex = 'P' AND POSITION('M' IN tr_scond) > 0 AND price > 0
        AND  time_m BETWEEN TIME '15:59:50' AND TIME '16:01:00'
      ORDER BY time_m, time_m_nano LIMIT 1
    """
    return float(conn.raw_sql(q).iloc[0, 0])


# =============================================================================
# 5. Plots
# =============================================================================

def plot_trajectory(traj: pd.DataFrame, sym: str, close_px: float | None = None):
    t = pd.to_datetime(traj['source_time'].str[:12], format='%H:%M:%S.%f')
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    a1.plot(t, traj['dollar_imbalance'] / 1e6, drawstyle='steps-post')
    a1.axhline(0, color='k', lw=0.5)
    a1.set_ylabel('Dollar imbalance ($M)')
    a1.set_title(f'{sym}: closing-auction imbalance messages')
    a2.plot(t, traj['reference_price'], drawstyle='steps-post', label='reference price')
    if 'indicative_match_price' in traj and (traj['indicative_match_price'] > 0).any():
        m = traj['indicative_match_price'] > 0
        a2.plot(t[m], traj.loc[m, 'indicative_match_price'], drawstyle='steps-post',
                label='indicative match price', alpha=0.7)
    if close_px:
        a2.axhline(close_px, color='r', ls='--', lw=1, label=f'close {close_px:.2f}')
    a2.set_ylabel('Price ($)')
    a2.legend()
    for a in (a1, a2):
        a.grid(alpha=0.3)
    a2.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%H:%M'))
    fig.tight_layout()
    return fig


def plot_imbalance_hist(ds: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(ds['dollar_imbalance'] / 1e6, bins=60)
    ax.axvline(0, color='k', lw=0.5)
    ax.set_xlabel('15:50 dollar imbalance ($M)')
    ax.set_ylabel('Number of symbols')
    ax.set_title(f'Dollar imbalance at 15:50, |imbalance| > ${DOLLAR_IMBALANCE_THRESHOLD:,.0f}')
    fig.tight_layout()
    return fig


def plot_signal(ds: pd.DataFrame, res, y: str = 'ret_to_close',
                ylabel: str = 'Return: 15:50 reference price to close'):
    x = ds['imbalance_frac']
    xs = np.linspace(x.min(), x.max(), 200)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, 1e4 * ds[y], s=8, alpha=0.5)
    ax.plot(xs, 1e4 * (res.params['const'] + res.params['imbalance_frac'] * xs), 'r', lw=1.5,
            label=(f"r (bp) = {1e4 * res.params['const']:.1f} + "
                   f"{1e4 * res.params['imbalance_frac']:.0f} s   "
                   f"R² = {res.rsquared:.3f}   t = {res.tvalues['imbalance_frac']:.1f}"))
    ax.axhline(0, color='k', lw=0.4)
    ax.axvline(0, color='k', lw=0.4)
    ax.set_xlabel('Signal s = signed imbalance / day volume')
    ax.set_ylabel(f'{ylabel} (bp)')
    ax.legend()
    fig.tight_layout()
    return fig


def plot_r2_by_snapshot(tab: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(tab['time'], tab['R2'], 'o-')
    ax.set_xlabel('Snapshot time')
    ax.set_ylabel('R² of return-to-close on signal')
    ax.set_title('Predictive power as the close approaches')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# =============================================================================
# 6. Command-line run
# =============================================================================

def _print_dict(title: str, d: dict):
    print(f'\n{title}')
    for k, v in d.items():
        print(f'  {k:<16} {v:>14,.4f}' if isinstance(v, float) else f'  {k:<16} {v:>14,}')


def main(date: str = DATE, use_wrds: bool = True, show: bool = True):
    imb, daily = load_day(date=date)
    closing = closing_messages(imb)
    print(f'\nMsgType 105 messages: {len(imb):,}   closing (C): {len(closing):,}')
    print('By auction type:', {AUCTION_TYPES.get(k, k): v
                               for k, v in imb['auction_type'].value_counts().items()})
    print(f'Symbols: {imb["symbol"].nunique():,}   with a closing print: '
          f'{daily["close_px"].notna().sum():,}')

    ds = signal_dataset(snapshot(closing), daily)
    print(f'\n{len(ds)} names with |15:50 dollar imbalance| > ${DOLLAR_IMBALANCE_THRESHOLD:,.0f}')
    print(f'Return to close: mean {1e4 * ds["ret_to_close"].mean():+.1f} bp   '
          f'std {1e4 * ds["ret_to_close"].std():.1f} bp')

    res = fit_signal(ds)
    print(res.summary().tables[1])
    print(f'R^2 = {res.rsquared:.4f}')
    _print_dict('Fundamental Law', information_ratio(res))

    print('\nSignal by snapshot time')
    print(r2_by_snapshot(closing, daily).to_string(index=False, float_format='%.4f'))

    _print_dict('Intraday ride-with (15:50 -> close, 5 bp slippage)',
                pl_summary(intraday_strategy(ds)))

    if use_wrds:
        try:
            conn = wrds_connect()
        except Exception as e:                       # no wrds package or no access
            print(f'\n[WRDS unavailable ({e}); skipping overnight trades]')
            conn = None
        if conn is not None:
            nxt = next_trading_date(date)
            exits = fetch_exit_mids(conn, list(ds['symbol']) + ['SPY'], nxt)
            spy_close = fetch_spy_close(conn, date)
            conn.close()
            spy_exit = float(exits.loc[exits['symbol'] == 'SPY', 'exit_px'].iloc[0])
            book = overnight_strategy(ds, exits[exits['symbol'] != 'SPY'])
            _print_dict(f'Overnight offset (close -> {EXIT_TIME} {nxt})', pl_summary(book))
            res_on = fit_signal(book, y='overnight_ret')
            print(f"  overnight_ret on signal: beta {res_on.params['imbalance_frac']:+.4f}  "
                  f"t {res_on.tvalues['imbalance_frac']:+.2f}  R^2 {res_on.rsquared:.4f}")
            _print_dict('Overnight offset + SPY hedge', spy_hedge(book, spy_close, spy_exit))

    if show:
        plot_signal(ds, res)
        plt.show()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--date', default=DATE, help=f'trade date YYYYMMDD (default {DATE})')
    ap.add_argument('--no-wrds', action='store_true', help='skip the overnight trades')
    ap.add_argument('--no-plot', action='store_true', help='do not show the plot')
    a = ap.parse_args()
    main(date=a.date, use_wrds=not a.no_wrds, show=not a.no_plot)
