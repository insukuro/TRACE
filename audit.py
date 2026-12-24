import scan as s
import collections
import csv
rows = []
for i in range(len(s.pl)):
    f, j, t, x, u, y = s.get(i)
    d = j['performanceData']
    o = [s.target() for _ in range(s.start(i))]
    e = list(s.events())
    c = collections.Counter(a[1] for a in e)
    k = [tm for tm, kind, a, b in e if kind == 2 and b in {v[0] for v in o}]
    rows.append([i + 1,
                 j['taskName'].replace('VT ',
                                       '').replace('VALORANT',
                                                   '').strip(),
                 len(o),
                 d['targetsTotal'],
                 int(d['hitsTotal']),
                 d['killTotal'],
                 c[8],
                 c[3],
                 c[5],
                 len(k),
                 round(max(k),
                       4) if k else '',
                 sum(v[3][0][0] == 1 for v in o),
                 int(j['score']),
                 d['shotsTotal'],
                 len(u),
                 len(e),
                 len(s.b) - s.p,
                 f,
                 j['taskId']])
    print(*rows[-1][:12])
with open('audit.csv', 'w', encoding='utf-8-sig', newline='') as h:
    w = csv.writer(h)
    w.writerow('index name objects targets hits kills e8 e3 e5 e2valid last2 static_samples score shots angles events tail_bytes uuid taskId'.split())
    w.writerows(rows)
