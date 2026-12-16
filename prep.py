"""Shared data prep: lot table + repeat-sales market index. Usage: import prep; prep.init(D)."""
import numpy as np, pandas as pd
D=None
def init(d):
    global D
    D=d
    exec(compile(_SRC, "prep_body", "exec"), globals())
_SRC = r'''
bids = pd.read_csv(f'{D}/bids.csv', parse_dates=['auction_date'])
bids = bids[bids['mode'] == 'ROAD'].copy()
bids['size'] = bids['size'].str.replace(r'\s+', ' ', regex=True).str.strip()
bids['series'] = bids['colliery'].str.strip() + ' | ' + bids['grade'] + ' | ' + bids['size']
# drop obvious typing errors: >2.5x or <0.4x the median of the same lot
key = ['auction_date', 'platform', 'series']
med = bids.groupby(key)['price'].transform('median')
bids = bids[(bids.price < 2.5 * med) & (bids.price > 0.4 * med)]

lots = bids.groupby(key).agg(colliery=('colliery', 'first'), grade=('grade', 'first'), size=('size', 'first'),
                             clear=('price', 'min'), top=('price', 'max'), qty=('qty', 'sum'), nbids=('price', 'size'),
                             wavg=('price', lambda s: np.average(s, weights=bids.loc[s.index, 'qty']))).reset_index()
lots = lots.sort_values('auction_date').reset_index(drop=True)

# ---------- history features (only past information) ----------
def series_feats(g):
    g = g.sort_values('auction_date').copy()
    g['prev_clear'] = g['clear'].shift(1)
    g['prev_wavg'] = g['wavg'].shift(1)
    g['prev3_clear'] = g['clear'].shift(1).rolling(3, min_periods=1).mean()
    g['prev_date'] = g['auction_date'].shift(1)
    g['n_hist'] = np.arange(len(g))
    g['floor_est'] = g['clear'].shift(1).expanding().min()      # lowest price ever cleared = proxy for reserve
    g['prev_nbids'] = g['nbids'].shift(1)
    g['prev_qty'] = g['qty'].shift(1)
    return g
lots = lots.groupby('series', group_keys=False).apply(series_feats)
lots['days_since'] = (lots['auction_date'] - lots['prev_date']).dt.days
lots['prev_ratio'] = lots['prev_clear'] / lots['floor_est']

# market momentum: ECL-wide median of (clear / floor_est) in previous 14 and 45 days, using past auctions only
lots['ratio'] = lots['clear'] / lots['floor_est']
daily = lots.dropna(subset=['ratio']).groupby('auction_date')['ratio'].median()
def past_window(d, days):
    w = daily[(daily.index < d) & (daily.index >= d - pd.Timedelta(days=days))]
    return w.mean() if len(w) else np.nan
ud = lots['auction_date'].unique()
mom14 = {d: past_window(pd.Timestamp(d), 14) for d in ud}
mom45 = {d: past_window(pd.Timestamp(d), 45) for d in ud}
lots['mkt14'] = lots['auction_date'].map(mom14)
lots['mkt45'] = lots['auction_date'].map(mom45)
# grade-group momentum (G1-G5 high grade, G6-G10 mid, washery W, G11+ low)
def ggroup(g):
    g = str(g).upper()
    if g.startswith('W'): return 'W'
    try: n = int(''.join(ch for ch in g if ch.isdigit()))
    except ValueError: return 'X'
    return 'HI' if n <= 5 else ('MID' if n <= 10 else 'LO')
lots['ggroup'] = lots['grade'].map(ggroup)


# ---- repeat-sales index: for every lot with a previous lot of the same type, log change; daily median ----
lots['dlog'] = np.log(lots['clear'] / lots['prev_clear'])
lots['gap'] = (lots['auction_date'] - lots['prev_date']).dt.days
dates = np.sort(lots['auction_date'].unique())

def build_index(upto):
    """Market index using only lots strictly before `upto`. Weekly steps from pairs with gap <= 45 days."""
    L = lots[(lots['auction_date'] < upto) & lots['dlog'].notna() & (lots['gap'] <= 45)]
    if L.empty: return pd.Series(dtype=float)
    # each pair says: log I(t) - log I(t_prev) = dlog. Solve by least squares on weekly grid.
    wk = lambda s: s.dt.to_period('W').dt.start_time
    t1, t0 = wk(L['auction_date']), wk(L['prev_date'])
    weeks = np.sort(pd.concat([t1, t0]).unique()); idx = {w: i for i, w in enumerate(weeks)}
    A = np.zeros((len(L) + 1, len(weeks))); b = np.zeros(len(L) + 1)
    for r, (a1, a0, y) in enumerate(zip(t1, t0, L['dlog'])):
        if a1 == a0: continue
        A[r, idx[a1]] += 1; A[r, idx[a0]] -= 1; b[r] = y
    A[-1, 0] = 1  # anchor
    lam = 2.0  # smoothness between consecutive weeks
    S = np.zeros((len(weeks) - 1, len(weeks)))
    for i in range(len(weeks) - 1): S[i, i], S[i, i + 1] = -lam, lam
    sol = np.linalg.lstsq(np.vstack([A, S]), np.concatenate([b, np.zeros(len(weeks) - 1)]), rcond=None)[0]
    return pd.Series(sol, index=pd.to_datetime(weeks))

def idx_at(ix, d):
    w = pd.Timestamp(d).to_period('W').start_time
    s = ix[ix.index <= w]
    return s.iloc[-1] if len(s) else (ix.iloc[0] if len(ix) else 0.0)

'''
