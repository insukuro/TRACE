import json
import zipfile
import glob
import struct
import numpy as np
z = zipfile.ZipFile("replays.zip")
pl = json.load(open(glob.glob('Voltaic*json')[0]))['playlist']
J = {j['taskId']: (f[:-5], j) for f in z.namelist()
     if f.endswith('.json') for j in [json.loads(z.read(f))]}


p = 0


def num():
    global p
    x = k = 0
    while True:
        c = b[p]
        p += 1
        x |= (c & 127) << k
        k += 7
        if c < 128:
            return (x >> 1) ^ -(x & 1)


def ar(d=1):
    global p
    n = num()
    if not n:
        return []
    a = np.frombuffer(b, '<f', n * d, p).reshape(n, d)
    p += 4 * n * d
    assert num() == 0
    return a


def pair():
    t = ar()
    v = ar(3)
    assert len(t) == len(v)
    return t.flatten(), v


def get(i):
    global p, b
    f, j = J[pl[i]['csContentId']]
    b = z.read(f + '.avro')
    p = 0
    t, x = pair()
    u, y = pair()
    return f, j, t, x, u, y


if __name__ == '__main__':
    for i in range(len(pl)):
        f, j, t, x, u, y = get(i)
        d = j['performanceData']
        print(i,
              j['taskName'].replace('VALORANT',
                                    ''),
              j['duration'],
              *[d[k] for k in ['shotsTotal',
                               'hitsTotal',
                               'killTotal',
                               'targetsTotal']],
              j['score'],
              len(t),
              len(u),
              b[p:p + 6].hex())


def after(i):
    global p
    f, j, *_ = get(i)
    pair()
    t = ar()
    n = num()
    assert n == len(t)
    for _ in range(n):
        l = num()
        p += l + 4
    if n:
        assert num() == 0
    for k in range(2):
        ar()
        ar()
    return num()


def start(i):
    global p
    assert after(i) == 1
    p += 9
    return num()


def obj():
    global p
    a = num()
    c = num()
    t = struct.unpack_from('<3f', b, p)
    p += 12
    return a, c, t, [(len(r), v[0]) for r, v in [pair(), pair(), pair()]]


def target():
    global p
    a = obj()
    ar()
    for _ in range(num()):
        ar(4)
    assert num() == 0
    ar()
    ar()
    ar()
    for _ in range(num()):
        num()
    assert num() == 0
    return a


def events():
    global p
    assert num() == 0
    for _ in range(num()):
        tm = struct.unpack_from('<f', b, p)[0]
        p += 4
        k, a, c, q = num(), num(), num(), num()
        if q == 1:
            n = num()
            p += n
        assert q in (0, 1)
        yield tm, k, a, c
    assert num() == 0
