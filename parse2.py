"""Robust parser for ECL coal value sheets (all layouts 2024-2026). Input: dir of pdftotext -layout .txt files."""
import re, sys, glob, os, csv
FULL = re.compile(r'(3250\d{6})\s+(617\d{7})\s+(\d\d[-./]\d\d[-./]\d{4}|#+)\s+(\d{4})\s+(.+?)\s+([GW]-?\d{1,2}[A-Z]?)\s+(.+?)\s+([123]\d{9})\s*(.*)$')
CONT = re.compile(r'^\s{15,}([GW]-?\d{1,2}[A-Z]?)\s+(.+?)\s+([123]\d{9})\s*(.*)$')
NUM = re.compile(r'(?<![\w.,])(\d{1,3}(?:,\d{2,3})*(?:\d+)?\.\d{2,3})(?!\d)')
num = lambda s: float(s.replace(',', ''))

def tail_nums(tail, strict=True):
    vals = [num(x) for x in NUM.findall(tail)]
    # qty then price; accept only if a later column equals qty x price (the coal value), within 1%
    for i in range(len(vals) - 1):
        q, p = vals[i], vals[i + 1]
        if 10 <= q <= 200000 and 500 <= p <= 60000:
            if not strict or any(abs(v / (q * p) - 1) < 0.01 for v in vals[i + 2:i + 5]):
                return q, p
    return None

def parse_text(txt, base, strict=True):
    m = re.match(r'ECL_(\d{4}-\d\d-\d\d)_(\w+?)_\d+\.(pdf|txt)', base)
    date, plat = m.group(1), m.group(2).replace('CMPDIL', 'CMPDI')
    mode = 'RAIL' if re.search(r'RAIL\s*MODE', txt[:800], re.I) else 'ROAD'
    rows, cand, last = [], 0, None
    for line in txt.splitlines():
        f = FULL.search(line)
        if f:
            cand += 1
            g = f.groups()
            colliery = re.sub(r'\s+', ' ', g[4]).strip()
            last = dict(colliery=colliery, loc_code=g[3])
            grade, size, cust, tail = g[5], g[6], g[7], g[8]
        else:
            c = CONT.match(line)
            if not (c and last): continue
            cand += 1
            grade, size, cust, tail = c.groups()
        qp = tail_nums(tail, strict)
        if not qp: continue
        rows.append(dict(file=base, auction_date=date, platform=plat, mode=mode, loc_code=last['loc_code'],
                         colliery=last['colliery'], grade=grade.replace('-', ''), size=re.sub(r'\s+', ' ', size).strip(),
                         cust_code=cust, qty=qp[0], price=qp[1]))
    return rows, cand

if __name__ == '__main__':
    allrows, rep = [], []
    for f in sorted(glob.glob(sys.argv[1] + '/*.txt')):
        txt = open(f, errors='ignore').read(); b = os.path.basename(f)
        rows, cand = parse_text(txt, b, True)
        how = 'strict'
        if cand and len(rows) < 0.8 * cand:
            lr, _ = parse_text(txt, b, False)
            import statistics as st
            ok = False
            if len(lr) >= 5:
                qs = [r['qty'] for r in lr]; ps = [r['price'] for r in lr]
                ratios = [p_ / q_ for p_, q_ in zip(ps, qs)]
                ok = st.pstdev(ratios) / (st.mean(ratios) or 1) > 0.25   # price not proportional to qty
            if ok and len(lr) > len(rows): rows, how = lr, 'lenient'
        for r in rows: r['parse'] = how
        allrows += rows; rep.append((os.path.basename(f), len(rows), cand))
    with open(sys.argv[2], 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(allrows[0].keys())); w.writeheader(); w.writerows(allrows)
    bad = [r for r in rep if r[1] < 0.95 * r[2] or r[1] == 0]
    print('files', len(rep), 'rows', len(allrows), 'files <95% parsed or empty', len(bad))
    for b in bad[:25]: print('  ', b)
