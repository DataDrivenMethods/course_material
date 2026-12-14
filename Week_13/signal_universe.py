"""
signal_universe.py

Point-in-time universe for signal_mvo_backtest.py: the top N companies by
market cap, reselected at the last trading day of each period (month by
default).

The selection logic is copied from Week_6/Big_10_Index.py:

1. Selection dates are the last trading day of each period (CRSP CIZ daily
   index calendar), from the last one before `start` through the last one on
   or before `end`.
2. Common stock only: securitytype = 'EQTY' and sharetype = 'NS'. This
   excludes ETFs and ADRs and keeps foreign-incorporated common stock.
3. Market cap is summed over share classes by company (permco), so
   GOOG/GOOGL count as one company. The top N companies are kept, with one
   row per share class (permno).

A list selected at the close of selection_date is held from the next day
through the next selection_date:

    effective_from = selection_date + 1 day
    effective_to   = next selection_date

Only lists held during [start, end] are returned. The list selected on the
last date, which would be held after `end`, is dropped.

Lists are saved to ./cache/universe_top{N}{m|d|}_{start}_{end}.h5 and any
saved build whose range covers [start, end] is reused.

Prefetch from the command line:

    python3 signal_universe.py --top-n 500 --start 2000-01-01 --end 2005-12-31

or call  load_or_build_universe(conn, 500, '2000-01-01', '2005-12-31').
"""

import os
import re
from pathlib import Path

import pandas as pd

CACHE_DIR = Path('cache')

# CRSP CIZ stock library: 'crsp_q_stock' (quarterly update, default) or
# 'crsp_a_stock' (annual). Set the CRSP_LIB environment variable to switch.
CRSP_LIB = os.environ.get('CRSP_LIB', 'crsp_q_stock')

UPDATE_PERIODS = ('year', 'month', 'day')


def universe_tag(top_n, start, end, update_period='month'):
    """'top500m_2000-01-01_2005-12-31' (m = monthly, d = daily, none = yearly)."""
    if update_period not in UPDATE_PERIODS:
        raise ValueError(f"update_period must be one of {UPDATE_PERIODS}")
    suffix = '' if update_period == 'year' else update_period[0]
    start = pd.Timestamp(start).strftime('%Y-%m-%d')
    end = pd.Timestamp(end).strftime('%Y-%m-%d')
    return f"top{top_n}{suffix}_{start}_{end}"


def _path(tag):
    return CACHE_DIR / f"universe_{tag}.h5"


def query_top_n(conn, top_n, start, end, update_period='month'):
    """Top-N lists from WRDS (the Big_10_Index.py query).

    Returns one row per (selection date, share class):
    dlycaldt, permno, permco, ticker, dlycap, company_cap, rank.
    """
    start = pd.Timestamp(start)
    end = pd.Timestamp(end).strftime('%Y-%m-%d')
    # Search starts one period before start (10 days for 'day') so the last
    # selection before start is found
    if update_period == 'day':
        lower = start - pd.Timedelta(days=10)
    else:
        offset = {'year': pd.offsets.YearBegin(1), 'month': pd.offsets.MonthBegin(1)}
        lower = start.to_period(update_period[0].upper()).start_time - offset[update_period]
    lower = lower.strftime('%Y-%m-%d')

    df = conn.raw_sql(f"""
        WITH last_trading_days AS (
            SELECT MAX(dlycaldt) AS last_date
            FROM {CRSP_LIB}.wrds_dailyindexret_query
            WHERE dlycaldt BETWEEN '{lower}' AND '{end}'
            GROUP BY DATE_TRUNC('{update_period}', dlycaldt)
        ),
        common_stock AS (
            -- DISTINCT: the view repeats some stock-days (e.g. ex-dividend dates)
            SELECT DISTINCT a.dlycaldt, a.permno, a.permco, a.ticker, a.dlycap
            FROM {CRSP_LIB}.wrds_dsfv2_query a
            JOIN last_trading_days b ON a.dlycaldt = b.last_date
            WHERE a.dlycap IS NOT NULL
              AND a.securitytype = 'EQTY'
              AND a.sharetype = 'NS'
        ),
        ranked_companies AS (
            SELECT dlycaldt, permco,
                   SUM(dlycap) AS company_cap,
                   ROW_NUMBER() OVER (PARTITION BY dlycaldt
                                      ORDER BY SUM(dlycap) DESC) AS rank
            FROM common_stock
            GROUP BY dlycaldt, permco
        )
        SELECT c.dlycaldt, c.permno, c.permco, c.ticker, c.dlycap, r.company_cap, r.rank
        FROM common_stock c
        JOIN ranked_companies r ON c.dlycaldt = r.dlycaldt AND c.permco = r.permco
        WHERE r.rank <= {int(top_n)}
        ORDER BY c.dlycaldt, r.rank, c.dlycap DESC
    """)
    df['dlycaldt'] = pd.to_datetime(df['dlycaldt'])
    if df.duplicated(['dlycaldt', 'permno']).any():
        raise ValueError("duplicate (date, permno) rows in the top-N lists")
    return df


def to_membership(df_pit, start):
    """Holding windows for each list. Keeps the last selection before start
    and all later ones; drops the final list (no next selection date)."""
    first = df_pit.loc[df_pit['dlycaldt'] < pd.Timestamp(start), 'dlycaldt'].max()
    m = df_pit[df_pit['dlycaldt'] >= first].rename(columns={'dlycaldt': 'selection_date'})
    sel = sorted(m['selection_date'].unique())
    nxt = dict(zip(sel[:-1], sel[1:]))
    m = m.assign(ticker=m['ticker'].fillna('').astype(str),
                 effective_from=m['selection_date'] + pd.Timedelta(days=1),
                 effective_to=pd.to_datetime(m['selection_date'].map(nxt)))
    m = m.dropna(subset=['effective_to'])
    return m.astype({'permno': 'int64', 'permco': 'int64', 'rank': 'int64',
                     'dlycap': 'float64', 'company_cap': 'float64'}).reset_index(drop=True)


def build_universe(conn, top_n, start, end, update_period='month'):
    """Query, convert to membership and save. Returns (tag, membership)."""
    tag = universe_tag(top_n, start, end, update_period)
    print(f"Building universe {tag} from WRDS ({CRSP_LIB}) ...")
    m = to_membership(query_top_n(conn, top_n, start, end, update_period), start)
    CACHE_DIR.mkdir(exist_ok=True)
    m.to_hdf(_path(tag), key='membership', mode='w', format='table',
             data_columns=['selection_date', 'permno', 'permco'])
    print(f"  {m['selection_date'].nunique()} lists, {m['permno'].nunique()} share classes "
          f"-> {_path(tag)}")
    return tag, m


def find_cached_universe(top_n, start, end, update_period='month'):
    """Tag of a saved build covering [start, end]: the exact one if present,
    otherwise the narrowest wider one. Each list depends only on its
    selection date, so a window of a longer build is the same universe."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    exact = universe_tag(top_n, start, end, update_period)
    prefix = exact.split('_')[0]
    pattern = re.compile(rf"universe_{prefix}_(\d{{4}}-\d\d-\d\d)_(\d{{4}}-\d\d-\d\d)\.h5")
    candidates = []
    for p in CACHE_DIR.glob(f"universe_{prefix}_*.h5"):
        mt = pattern.fullmatch(p.name)
        if mt and pd.Timestamp(mt[1]) <= start and pd.Timestamp(mt[2]) >= end:
            tag = p.name.removeprefix('universe_').removesuffix('.h5')
            candidates.append((tag != exact, pd.Timestamp(mt[2]) - pd.Timestamp(mt[1]), tag))
    return sorted(candidates)[0][2] if candidates else None


def load_or_build_universe(conn, top_n, start, end, update_period='month'):
    """(tag, membership) with the lists held during [start, end].

    Reuses a saved build that covers the range, otherwise builds one (the
    prefetch). conn may be None if a saved build exists.
    """
    tag = find_cached_universe(top_n, start, end, update_period)
    if tag is None:
        if conn is None:
            raise FileNotFoundError(f"no saved universe covers {start}..{end}")
        tag, m = build_universe(conn, top_n, start, end, update_period)
    else:
        print(f"Loading saved universe {_path(tag)}")
        m = pd.read_hdf(_path(tag), key='membership')
    m = m[(m['effective_to'] >= pd.Timestamp(start))
          & (m['effective_from'] <= pd.Timestamp(end))]
    return tag, m.reset_index(drop=True)


if __name__ == '__main__':
    import argparse
    import wrds

    p = argparse.ArgumentParser(description="Prefetch the top-N market-cap universe")
    p.add_argument('--top-n', type=int, default=500)
    p.add_argument('--start', default='2000-01-01')
    p.add_argument('--end', default='2005-12-31')
    p.add_argument('--update-period', default='month', choices=UPDATE_PERIODS)
    p.add_argument('--wrds-user', default='cpehlivanian')
    a = p.parse_args()

    conn = wrds.Connection(wrds_username=a.wrds_user)
    tag, m = load_or_build_universe(conn, a.top_n, a.start, a.end, a.update_period)
    conn.close()
    lists = [set(v) for _, v in m.groupby('selection_date')['permco']]
    turnover = [len(x ^ y) / a.top_n for x, y in zip(lists[:-1], lists[1:])]
    print(f"{tag}: {m['selection_date'].nunique()} lists, {m['permno'].nunique()} share classes, "
          f"avg membership turnover {pd.Series(turnover).mean():.1%} per period")
