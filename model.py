"""Coal e-auction clearing-price model: build lot table, features, walk-forward back-test, final predictions."""
import sys, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

D = sys.argv[1]  # working dir with bids.csv, macro.csv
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

# ---------- calendar / season ----------
m = lots['auction_date'].dt.month
lots['month'] = m
lots['monsoon'] = m.isin([6, 7, 8, 9]).astype(int)            # mining slows, brick kilns stop
lots['kiln_season'] = m.isin([11, 12, 1, 2, 3, 4, 5]).astype(int)  # brick kilns fire Nov-May
lots['fy_end'] = (m == 3).astype(int)                          # March year-end push
lots['winter_power'] = m.isin([12, 1, 2]).astype(int)
lots['summer_power'] = m.isin([4, 5, 6]).astype(int)            # peak power demand, plants stock up
lots['dow'] = lots['auction_date'].dt.dayofweek

# ---------- macro (monthly, lagged one month so it is known before the auction) ----------
mac = pd.read_csv(f'{D}/macro.csv')
mac['month_dt'] = pd.to_datetime(mac['month'] + '-01')
mac = mac.set_index('month_dt').sort_index()
lots['mkey'] = lots['auction_date'].dt.to_period('M').dt.to_timestamp() - pd.offsets.MonthBegin(1)
lots['hba_lag1'] = lots['mkey'].map(mac['hba_usd'])
lots['hba_chg3'] = lots['mkey'].map(mac['hba_usd'].pct_change(3))
lots['cil_prem_lag1'] = lots['mkey'].map(mac['cil_premium_pct'])
lots['cil_alloc_lag1'] = lots['mkey'].map(mac['cil_alloc_pct'])

for c in ['platform', 'ggroup', 'colliery', 'size']:
    lots[c + '_c'] = lots[c].astype('category').cat.codes

BASE = ['prev_clear', 'prev3_clear', 'prev_wavg', 'floor_est', 'prev_ratio', 'days_since', 'n_hist', 'prev_nbids',
        'prev_qty', 'platform_c', 'ggroup_c', 'colliery_c', 'size_c', 'mkt14', 'mkt45']
SEASON = ['month', 'monsoon', 'kiln_season', 'fy_end', 'winter_power', 'summer_power', 'dow']
MACRO = ['hba_lag1', 'hba_chg3', 'cil_prem_lag1', 'cil_alloc_lag1']

data = lots.dropna(subset=['prev_clear']).copy()
data['y'] = np.log(data['clear'] / data['prev_clear'])        # model the change vs last clearing price

def usable(train, feats):
    return [f for f in feats if train[f].notna().sum() > 30 and train[f].nunique(dropna=True) > 1]

def fit(train, feats, q=None):
    feats = usable(train, feats)
    kw = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0)
    mdl = HistGradientBoostingRegressor(loss='quantile', quantile=q, **kw) if q else HistGradientBoostingRegressor(**kw)
    mdl.fit(train[feats], train['y']); mdl.feats_ = feats; return mdl

def backtest(feats, start='2025-07-01'):
    months = pd.period_range(start, data['auction_date'].max(), freq='M')
    out = []
    for p in months:
        tr = data[data['auction_date'] < p.start_time]
        te = data[(data['auction_date'] >= p.start_time) & (data['auction_date'] <= p.end_time)]
        if len(te) == 0 or len(tr) < 200: continue
        te = te.copy()
        m50 = fit(tr, feats); te['pred'] = te['prev_clear'] * np.exp(m50.predict(te[m50.feats_]))
        m10 = fit(tr, feats, 0.1); te['q10'] = te['prev_clear'] * np.exp(m10.predict(te[m10.feats_]))
        m90 = fit(tr, feats, 0.9); te['q90'] = te['prev_clear'] * np.exp(m90.predict(te[m90.feats_]))
        out.append(te)
    return pd.concat(out)

def score(bt, col='pred'):
    ape = (bt[col] - bt['clear']).abs() / bt['clear']
    return dict(n=len(bt), mape=round(100 * ape.mean(), 1), median_ape=round(100 * ape.median(), 1),
                within5=round(100 * (ape <= 0.05).mean(), 1), within10=round(100 * (ape <= 0.10).mean(), 1))

if __name__ == '__main__':
    res = {}
    bt_full = backtest(BASE + SEASON + MACRO)
    bt_full['naive'] = bt_full['prev_clear']
    bt_full['naive_mkt'] = bt_full['prev_clear'] * (bt_full['mkt14'] / bt_full['prev_ratio']).clip(0.7, 1.4).fillna(1)
    res['naive_last_price'] = score(bt_full, 'naive')
    res['model_full'] = score(bt_full)
    res['interval_80_coverage'] = round(100 * ((bt_full.clear >= bt_full.q10) & (bt_full.clear <= bt_full.q90)).mean(), 1)
    res['model_no_macro'] = score(backtest(BASE + SEASON))
    res['model_history_only'] = score(backtest(BASE))
    # by month and by grade group
    bt_full['m'] = bt_full['auction_date'].dt.to_period('M').astype(str)
    res['by_month'] = bt_full.groupby('m').apply(lambda g: score(g)['mape']).to_dict()
    res['by_month_naive'] = bt_full.groupby('m').apply(lambda g: score(g, 'naive')['mape']).to_dict()
    res['by_grade'] = bt_full.groupby('ggroup').apply(lambda g: score(g)).to_dict()
    bt_full.to_csv(f'{D}/backtest.csv', index=False)
    lots.to_csv(f'{D}/lots.csv', index=False)
    json.dump(res, open(f'{D}/backtest_summary.json', 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k not in ('by_grade',)}, indent=1, default=str))
