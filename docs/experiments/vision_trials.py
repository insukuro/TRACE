"""Run paired tests on identical camera frames without motor feedback."""
from reproduce import *
from trace_studio.render.raster import render
from trace_studio.vision.detector import detect
from trace_studio.vision.tracking import match
from math import dist

def variants():
    for bg in ('Сетка','Однотонный','Текстура'):
        for method in ('HSV','Яркость'):
            for morph in (True,False):
                yield "segment",dict(background=bg,method=method,morph=morph)
    for k,levels in dict(periphery=[True,False],radius=[3,5,10],levels=[1,2,3],blur=[.25,.5,1.],noise=[0,5,10,20]).items():
        for v in levels:
            for seed in range(42,47) if k=='noise' else [42]:
                yield k, {k:v,'seed':seed}

def trial(i):
    s=sim(i)
    rows=[]
    for tick in range(60,7200,240):
        t=tick/120
        bg_cache={}
        for factor,changes in variants():
            c=DEFAULTS|changes
            key=c['background']
            if key not in bg_cache:
                bg_cache[key]=render(s.balls(t),s.aim(t),c,True)
            rgb,truth=bg_cache[key]
            start=time.perf_counter()
            try:
                image,mask,det=detect(rgb,c,tick)
            except ValueError:
                rows.append(dict(index=i,tick=tick,factor=factor,variant=json.dumps(changes,ensure_ascii=False),visible=len(truth),det=None,tp=None,ms=None))
                continue
            elapsed=1000*(time.perf_counter()-start)
            pairs=match([[dist(v[:2],a["centroid"])/v[2] for a in det] for v in truth.values()],1)
            rows.append(dict(index=i,tick=tick,factor=factor,variant=json.dumps(changes,ensure_ascii=False),visible=len(truth),det=len(det),tp=len(pairs),ms=elapsed))
    with (RAW/f'vision{i:02}.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=="__main__":
    for i in [14,12,1,17]:
        trial(i)
        print(i,flush=True)

