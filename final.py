"""Calibration of win-chance on the back-test + current price table for every lot type."""
import sys, json, numpy as np, pandas as pd
D = sys.argv[1]
sys.path.insert(0, D); import prep; prep.init(D)
lots, build_index, idx_at = prep.lots, prep.build_index, prep.idx_at
if 'series' not in lots: lots['series'] = lots['colliery'].str.strip() + ' | ' + lots['grade'] + ' | ' + lots['size']
bt = pd.read_csv(f'{D}/backtest3.csv', parse_dates=['auction_date', 'prev_date'])
bt = bt.sort_values('auction_date')
bt['r'] = np.log(bt['clear'] / bt['base'])  # model B (index-adjusted last price)

# rolling residual quantiles from the previous 120 days -> win chance calibration
QS = np.linspace(0.05, 0.95, 19)
rows = []
for d, g in bt.groupby('auction_date'):
    past = bt[(bt['auction_date'] < d) & (bt['auction_date'] >= d - pd.Timedelta(days=120))]['r']
    if len(past) < 40: continue
    q = np.quantile(past, QS)
    for _, r in g.iterrows():
        rows.append(dict(d=d, clear=r['clear'], base=r['base'], q10=r['base'] * np.exp(np.quantile(past, .1)),
                         q50=r['base'] * np.exp(np.quantile(past, .5)), q90=r['base'] * np.exp(np.quantile(past, .9)),
                         q75=r['base'] * np.exp(np.quantile(past, .75))))
c = pd.DataFrame(rows)
cal = {
    'lots_tested': len(c),
    'clearing_price_inside_80pct_range': round(100 * ((c.clear >= c.q10) & (c.clear <= c.q90)).mean(), 1),
    'win_rate_if_bid_at_q50': round(100 * (c.clear <= c.q50).mean(), 1),
    'win_rate_if_bid_at_q75': round(100 * (c.clear <= c.q75).mean(), 1),
    'win_rate_if_bid_at_q90': round(100 * (c.clear <= c.q90).mean(), 1),
}

# ---------------- current table (as of the latest auction in the data) ----------------
today = lots['auction_date'].max() + pd.Timedelta(days=1)
ix = build_index(today)
last_known = ix.iloc[-1]
recent_r = bt[bt['auction_date'] >= bt['auction_date'].max() - pd.Timedelta(days=120)]['r']
rq = {f'q{int(round(q*100))}': float(np.quantile(recent_r, q)) for q in QS}
latest = lots.sort_values('auction_date').groupby('series').tail(1)
latest = latest[latest['auction_date'] >= today - pd.Timedelta(days=150)].copy()
out = []
for _, r in latest.iterrows():
    base = r['clear'] * np.exp(last_known - idx_at(ix, r['auction_date']))
    hist = lots[lots.series == r['series']].sort_values('auction_date').tail(8)
    out.append(dict(colliery=r['colliery'], grade=r['grade'], size=r['size'], last_date=str(r['auction_date'].date()),
                    last_clear=round(r['clear']), last_top=round(r['top']), last_qty=round(r['qty']),
                    est=round(base), q=[round(base * np.exp(rq[k])) for k in sorted(rq, key=lambda s: int(s[1:]))],
                    hist=[[str(h['auction_date'].date()), round(h['clear']), round(h['top'])] for _, h in hist.iterrows()],
                    n_auctions=int((lots.series == r['series']).sum())))
out.sort(key=lambda x: (x['colliery'], x['grade'], x['size']))
# market index (weekly), as % vs 1 Jan 2025
ixs = np.exp(ix - idx_at(ix, '2025-01-06')) * 100
mkt = [[str(d.date()), round(float(v), 1)] for d, v in ixs.items() if d >= pd.Timestamp('2024-09-01')]
bt['m'] = bt['auction_date'].dt.to_period('M').astype(str)
acc = {m: dict(model=round(100 * (abs(g.base - g.clear) / g.clear).mean(), 1),
               last_price=round(100 * (abs(g.prev_clear - g.clear) / g.clear).mean(), 1), lots=len(g)) for m, g in bt.groupby('m')}
s3 = json.load(open(f'{D}/backtest3_summary.json'))
summary = dict(as_of=str((today - pd.Timedelta(days=1)).date()), quantiles=[int(round(q * 100)) for q in QS], lots=out,
               market_index=mkt, calibration=cal, accuracy_by_month=acc,
               tests={k: v for k, v in s3.items() if not k.startswith('by_')},
               n_bids=int(len(prep.bids)), n_auctions=int(prep.bids['file'].nunique()) if 'file' in prep.bids else None,
               first_date=str(prep.bids['auction_date'].min().date()))
json.dump(summary, open(f'{D}/predictions.json', 'w'), default=str)
print(json.dumps(cal, indent=1)); print('lot types', len(out), 'as of', summary['as_of'])
print([ (o['colliery'], o['grade'], o['size'], o['last_clear'], o['est'], o['q'][9], o['q'][14]) for o in out if 'Sonepur' in o['colliery'] or 'Mandarboni' in o['colliery'] or 'Khottadih' in o['colliery']])
