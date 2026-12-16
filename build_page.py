"""Puts predictions.json + macro.csv into page_template.html -> coal_bid_planner.html.
Usage: python3 build_page.py <folder>"""
import sys, json, pandas as pd
D = sys.argv[1]
d = json.load(open(f'{D}/predictions.json'))
m = pd.read_csv(f'{D}/macro.csv')
d['macro'] = [[r.month, r.hba_usd, r.cil_premium_pct, r.cil_alloc_pct] for r in m.itertuples()]
html = open(f'{D}/page_template.html').read().replace('__DATA__', json.dumps(d, separators=(',', ':'), default=str))
open(f'{D}/coal_bid_planner.html', 'w').write(html)
print('page built, data as of', d['as_of'])
