"""
IEOR E4576 Assignment 12: the NYSE closing-auction imbalance trade. STARTER.

Running this script loads the day and builds
    imb      every MsgType 105 imbalance message (all auction types)
    daily    one row per symbol: close_px, close_vol, close_time, total_vol
    closing  the closing-auction imbalance messages (auction_type C)
Fill in every TODO, starting with the counts at the end of question1().
The script stops at the first unfinished question from Question 2 on.

    python HW_Week12.py             # all questions
    python HW_Week12.py --no-wrds   # skip Question 6
    python HW_Week12.py --cache     # save/reuse the parsed day (ibf_<date>.pkl)

In IPython, `%run HW_Week12.py` leaves imb, daily, closing, ds, ...
in the namespace.
"""

import argparse
import gzip
import os
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
DATA_DIRS = [HERE]                   # files from s3://ieor4576-2026-data/Homework/Week_12/
TARGET_DATE = '20260701'
NEXT_DATE = '20260702'               # next trading day
THRESHOLD = 500_000                  # |dollar imbalance| filter at the snapshot
DOLLAR_PER_NAME = 100_000
EXIT_TIME = '09:45:00'

# =============================================================================
# Question 1: load the data
# =============================================================================

IBF_COLS = [
    'msg_type', 'seq_num', 'source_time', 'symbol', 'symbol_seq_num',
    'reference_price', 'paired_qty', 'total_imbalance_qty', 'market_imbalance_qty',
    'auction_time', 'auction_type', 'imbalance_side', 'cont_book_clearing_price',
    'auction_interest_clearing_price', 'ssr_filing_price', 'indicative_match_price',
    'upper_collar', 'lower_collar', 'auction_status', 'freeze_status', 'num_extensions',
    'unpaired_qty', 'unpaired_side', 'significant_imbalance',
]
NUMERIC_COLS = ['reference_price', 'paired_qty', 'total_imbalance_qty', 'market_imbalance_qty',
                'cont_book_clearing_price', 'indicative_match_price', 'unpaired_qty']


def parse_ibf_file(path):
    """One pass over a gz file. Keeps every MsgType 105 row, the closing-cross
    print per symbol (MsgType 111, cross_type '6') and the day volume per symbol
    (MsgTypes 103, 104, 110, 111)."""
    imb_rows, closes, day_vol = [], {}, defaultdict(int)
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
                    if len(row) > 8 and row[8] == '6':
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


def load_day(files):
    """imb: one row per MsgType 105 message plus signed_qty and dollar_imbalance.
    daily: one row per symbol with close_px, close_vol, close_time, total_vol."""
    imbs, dailies = [], []
    for p in files:
        rows, closes, vol = parse_ibf_file(p)
        imbs.append(pd.DataFrame(rows, columns=IBF_COLS))
        dailies.append(pd.DataFrame([(s, *c) for s, c in closes.items()],
                                    columns=['symbol', 'close_px', 'close_vol', 'close_time'])
                       .merge(pd.DataFrame(list(vol.items()), columns=['symbol', 'total_vol']),
                              on='symbol', how='outer'))
        print(f'  parsed {p.name}: {len(rows):,} imbalance messages')
    imb = pd.concat(imbs, ignore_index=True)
    for c in NUMERIC_COLS:
        imb[c] = pd.to_numeric(imb[c], errors='coerce')
    imb['auction_type'] = imb['auction_type'].str.strip()
    imb['imbalance_side'] = imb['imbalance_side'].str.strip()
    imb['signed_qty'] = imb['imbalance_side'].map({'B': 1, 'S': -1}).fillna(0) * imb['total_imbalance_qty']
    imb['dollar_imbalance'] = imb['signed_qty'] * imb['reference_price']
    dailies = [d for d in dailies if d['close_px'].notna().any()] or dailies
    daily = (pd.concat(dailies, ignore_index=True).groupby('symbol', as_index=False)
             .agg(close_px=('close_px', 'first'), close_vol=('close_vol', 'first'),
                  close_time=('close_time', 'first'), total_vol=('total_vol', 'sum')))
    return imb, daily


def question1(cache=False):
    data_dir = next((d for d in DATA_DIRS if list(d.glob(f'EQY_US_NYSE_IBF_*_{TARGET_DATE}.gz'))), None)
    if data_dir is None:
        raise FileNotFoundError(f'no EQY_US_NYSE_IBF_*_{TARGET_DATE}.gz in {DATA_DIRS}')
    pkl = HERE / f'ibf_{TARGET_DATE}.pkl'
    if cache and pkl.exists():
        imb, daily = pd.read_pickle(pkl)
    else:
        files = sorted(data_dir.glob(f'EQY_US_NYSE_IBF_*_{TARGET_DATE}.gz'))
        print(f'Parsing {len(files)} files in {data_dir.resolve()} (about 3 minutes)')
        imb, daily = load_day(files)
        if cache:
            pd.to_pickle((imb, daily), pkl)

    # closing: the closing-auction imbalance messages (not prints), by symbol and time
    closing = (imb[imb['auction_type'] == 'C']
               .sort_values(['symbol', 'source_time']).reset_index(drop=True))

    # TODO: fill in the counts.
    n_msgs    = None      # number of MsgType 105 messages (rows of imb)
    by_type   = None      # number of messages for each auction_type (a dict)
    n_symbols = None      # number of unique symbols in imb
    n_close   = None      # number of symbols in daily with a closing print (close_px not missing)

    # TODO (for the written part): find the symbols that appear in imb but have no closing
    #       print. How many have a suffix (a space in the ticker, e.g. 'AHT PRD')? What is
    #       paired_qty in their last closing message?

    print('\nQuestion 1')
    print(f'  MsgType 105 messages : {n_msgs}')
    print(f'  by auction_type      : {by_type}')
    print(f'  unique symbols       : {n_symbols}')
    print(f'  with a closing print : {n_close}')
    return imb, daily, closing


# =============================================================================
# Question 2: the 15:50 snapshot and the signed return to the close
# =============================================================================

def snapshot(closing, hhmmss='15:50:00'):
    """First closing-auction message per symbol at or after hhmmss."""
    # TODO: keep rows of `closing` with source_time >= hhmmss, then the first row per symbol
    raise NotImplementedError


def build_dataset(snap, daily, threshold=THRESHOLD):
    """Names with |dollar imbalance| > threshold, joined to the close, with columns
         ret_to_close = close_px / reference_price - 1
         side         = sign(signed_qty)
         s            = signed_qty / total_vol"""
    # TODO
    raise NotImplementedError


def question2(closing, daily):
    # TODO: ds = build_dataset(snapshot(closing), daily). Print the number of names and of buy
    #       and sell imbalances. With r = ret_to_close in bp, print the mean and std of r, and
    #       the mean of side * r, the fraction with side * r > 0. Plot histograms of side * r
    #       and side * (r - mean r).
    raise NotImplementedError


# =============================================================================
# Question 3: signal, regression, IC and IR
# =============================================================================

def fit(ds, y='ret_to_close', x='s'):
    """OLS of ds[y] on a constant and ds[x] (statsmodels)."""
    # TODO
    raise NotImplementedError


def question3(ds):
    # TODO: fit, print alpha, beta, t(beta), R^2. IC = sign(beta) sqrt(R^2), IR = IC sqrt(252).
    #       Scatter s against the return with the fitted line.
    raise NotImplementedError


# =============================================================================
# Question 4: decay
# =============================================================================

def question4(closing, daily):
    # TODO: for each snapshot 15:50:00, 15:51:00, ..., 15:59:00 rebuild the dataset, refit,
    #       and collect n, beta, t, R^2 in a DataFrame. Print it and plot R^2 against time.
    raise NotImplementedError


# =============================================================================
# Question 5: intraday ride-with
# =============================================================================

def intraday(ds, slip_bps=5):
    """Per name: fill = reference_price (1 + side slip), shares = side round(DOLLAR_PER_NAME / fill),
    pl = shares (close_px - fill), notional = |shares| fill."""
    # TODO
    raise NotImplementedError


def question5(ds):
    # TODO: net P&L, P&L in bp of notional and hit rate for slippage 0, 2, 5, 8, 10, 12, 15, 20 bp.
    #       Find the break-even slippage (np.interp).
    raise NotImplementedError


# =============================================================================
# Question 6: overnight offset and SPY hedge (WRDS)
# =============================================================================

def fetch_exit_mids(conn, symbols):
    """DataFrame with columns symbol, exit_px: the first NBBO midpoint at or after
    EXIT_TIME on NEXT_DATE for each symbol (Question 6a)."""
    syms = sorted({s for s in symbols if s.isalpha()})        # skip suffixed tickers
    sym_list = ",".join(f"'{s}'" for s in syms)               # for a  sym_root IN (...)  clause
    # TODO: write the query on taqm_2026.nbbom_{NEXT_DATE}. Columns: sym_root, sym_suffix,
    #       time_m, time_m_nano, best_bid, best_ask. For each symbol: the midpoint of the
    #       first valid quote (positive bid, ask above bid) at or after 09:45, common
    #       stock only.
    q = None
    return conn.raw_sql(q)


def fetch_spy_close(conn):
    """SPY official close on TARGET_DATE (Question 6a)."""
    # TODO: write the query on taqm_2026.ctm_{TARGET_DATE}. Columns: sym_root, sym_suffix,
    #       ex, tr_scond, price, time_m, time_m_nano. The official close is the first
    #       NYSE Arca print just after 16:00 whose sale conditions include 'M'.
    q = None
    return float(conn.raw_sql(q).iloc[0, 0])


def question6(ds):
    import wrds
    conn = wrds.Connection(wrds_username=os.environ.get('WRDS_USERNAME'))
    exits = fetch_exit_mids(conn, list(ds['symbol']) + ['SPY'])
    spy_close = fetch_spy_close(conn)
    conn.close()
    spy_exit = float(exits.loc[exits['symbol'] == 'SPY', 'exit_px'].iloc[0])
    # TODO: book = ds joined to the exits. side = -sign(signed_qty), entry at close_px,
    #       shares = side round(DOLLAR_PER_NAME / close_px), pl = shares (exit_px - close_px).
    #       Print P&L, P&L in bp and hit rate. Regress exit_px / close_px - 1 on s.
    #       Hedge: net = sum side * notional, spy_shares = -round(net / spy_close).
    #       Print net, SPY P&L and hedged P&L.
    raise NotImplementedError


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-wrds', action='store_true', help='skip Question 6')
    ap.add_argument('--cache', action='store_true', help='save/reuse the parsed day')
    a = ap.parse_args()

    imb, daily, closing = question1(cache=a.cache)
    try:
        ds = question2(closing, daily)
        res = question3(ds)
        tab = question4(closing, daily)
        sens = question5(ds)
        if not a.no_wrds:
            book = question6(ds)
    except NotImplementedError:
        print('\n(stopped at the first unfinished question)')
    plt.show()
