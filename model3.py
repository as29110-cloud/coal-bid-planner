"""Model v3 (week-by-week, as used in real life: predict each auction with data up to the day before).
pred = last clearing price of the lot type x market-index move since then x (momentum + season + macro adjustment)."""
import sys, json, numpy as np, pandas as pd
D = sys.argv[1]
sys.path.insert(0, D); import prep; prep.init(D)
lots, build_index, idx_at = prep.lots, prep.build_index, prep.idx_at
data = lots.dropna(subset=['prev_clear']).copy()
mac = pd.read_csv(f'{D}/macro.csv'); mac['m'] = pd.to_datetime(mac['month'] + '-01'); mac = mac.set_index('m')

def predict_day(d, ix, hist, alpha, season_w, macro_w):
    """Adjustment factors for an auction on day d, using index ix built from data before d."""
    last_w = ix.index.max()
    recent = ix[ix.index >= last_w - pd.Timedelta(days=28)]
    mom = (recent.iloc[-1] - recent.iloc[0]) / max(1, (recent.index[-1] - recent.index[0]).days) if len(recent) > 1 else 0
    ahead = max(0, (pd.Timestamp(d) - last_w).days)
    adj = alpha * mom * min(ahead, 21)
    if season_w:   # average index change in the same calendar month in earlier years (per day), times days ahead
        dd = ix.diff().dropna(); dd = dd[dd.index.month == pd.Timestamp(d).month]
        dd = dd[dd.index.year < pd.Timestamp(d).year]
        if len(dd): adj += season_w * dd.mean() / 7 * min(ahead + 7, 28)
    if macro_w:    # last month's change in imported coal price (HBA) passes through partly
        mk = pd.Timestamp(d).to_period('M').to_timestamp() - pd.offsets.MonthBegin(1)
        h = mac['hba_usd']
        if mk in h.index and (mk - pd.offsets.MonthBegin(1)) in h.index:
            adj += macro_w * np.log(h[mk] / h[mk - pd.offsets.MonthBegin(1)])
    return adj, mom

def run(alpha=0.0, season_w=0.0, macro_w=0.0, start='2025-07-01'):
    te_all = data[data['auction_date'] >= start].copy()
    preds, base = {}, {}
    for d in np.sort(te_all['auction_date'].unique()):
        ix = build_index(pd.Timestamp(d))
        if ix.empty: continue
        rows = te_all[te_all['auction_date'] == d]
        adj, _ = predict_day(d, ix, None, alpha, season_w, macro_w)
        last_known = ix.iloc[-1]
        for i, r in rows.iterrows():
            b = r['prev_clear'] * np.exp(last_known - idx_at(ix, r['prev_date']))
            base[i], preds[i] = b, b * np.exp(adj)
    te_all['base'] = pd.Series(base); te_all['pred'] = pd.Series(preds)
    return te_all.dropna(subset=['pred'])

def score(bt, col='pred'):
    ape = (bt[col] - bt['clear']).abs() / bt['clear']
    return dict(n=len(bt), mape=round(100 * ape.mean(), 2), median_ape=round(100 * ape.median(), 2),
                within5=round(100 * (ape <= 0.05).mean(), 1), within10=round(100 * (ape <= 0.10).mean(), 1),
                bias=round(100 * ((bt[col] - bt['clear']) / bt['clear']).mean(), 2))

if __name__ == '__main__':
    res = {}
    b0 = run()
    b0['naive'] = b0['prev_clear']
    res['A_last_price_only'] = score(b0, 'naive')
    res['B_plus_market_index'] = score(b0)
    for a in (0.5, 1.0):
        res[f'C_plus_momentum_{a}'] = score(run(alpha=a))
    res['D_plus_season'] = score(run(alpha=0.5, season_w=1.0))
    res['E_plus_imported_coal_price'] = score(run(alpha=0.5, macro_w=0.5))
    best = run(alpha=0.5)
    best.to_csv(f'{D}/backtest3.csv', index=False)
    best['m'] = best['auction_date'].dt.to_period('M').astype(str)
    b0['m'] = b0['auction_date'].dt.to_period('M').astype(str)
    res['by_month_best_vs_last_price'] = {m: (score(g)['mape'], score(b0[b0.m == m], 'naive')['mape']) for m, g in best.groupby('m')}
    json.dump(res, open(f'{D}/backtest3_summary.json', 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith('by_')}, indent=1))
    print(res['by_month_best_vs_last_price'])
