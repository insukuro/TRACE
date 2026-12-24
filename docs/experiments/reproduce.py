"""TRACE 1.1 • run from the project root with the original replay set."""
import os,sys,time,json,csv,gzip,statistics,concurrent.futures as cf
from pathlib import Path
from functools import lru_cache
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
os.environ['OPENBLAS_NUM_THREADS']='1'
from trace_studio.evaluation.experiment import Experiment,holding
from trace_studio.render.simulation import ReplaySimulation,axes,ray_angle
from trace_studio.io.dataset import load_dataset
from trace_studio.domain.config import DEFAULTS
import cv2,numpy as np
cv2.setNumThreads(1)
RAW=HERE/'raw'
CFG=HERE/'configurations'
for p in (RAW,CFG):p.mkdir(exist_ok=True)
@lru_cache(None)
def records():
    return load_dataset(ROOT/'replays.zip',next(ROOT.glob('*Playlist.json'))).records
@lru_cache(None)
def sim(i):
    return ReplaySimulation.load(records()[i-1])
def save(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def run(job):
    key,i,c,seconds=job
    cfg=DEFAULTS|c
    out=RAW/(key+'.json')
    if out.exists():return key
    s=sim(i)
    e=Experiment(s,cfg)
    begin=time.perf_counter()
    while not e.done and (not seconds or len(e.frames)<seconds*120): e.tick()
    f=e.frames
    elapsed=time.perf_counter()-begin
    if not seconds:
        r=e.result()
        r.pop('uuid',None);r.pop('taskId',None)
        save(RAW/(key+'.result'),r)
        if i in (1,6,7,12,14,18,20):
            with gzip.open(RAW/(key+'.json.gz'),'wt',encoding='utf8',compresslevel=2) as z:
                json.dump(f,z,ensure_ascii=False)
    save(CFG/(key+'.json'),cfg)
    rays=[axes(*x['aim'])[2] for x in f]
    path=sum(ray_angle(a,b) for a,b in zip(rays,rays[1:]))
    v=sum(a['valid'] for a in f)
    on,loss,wait=holding(f,'model_in')
    lat=[x['latency'] for x in f[::2]]
    err=[x['model_error'] for x in f if x['model_error'] is not None]
    row=dict(key=key,index=i,scenario=s.name,protocol=e.mode,seed=cfg['seed'],ticks=len(f),wall_s=elapsed,
        hits=len(e.hits),shots=len(e.shots),conflicts=e.conflicts,ambiguous=e.ambiguous,valid=v,on=on,
        hold=100*on/v if v else None,loss=loss,recovery_ms=wait,path_deg=path,
        error=statistics.mean(err) if err else None,first_s=next((k/120 for k,a in enumerate(f) if a['tracks']),None),
        lk=sum(any(a['flow'] is not None for a in x['tracks']) for x in f[::2]),p50=float(np.median(lat)),p95=float(np.percentile(lat,95)),
        **{k:e.counts[k] for k in ('tp','det','visible','switch')})
    save(out,row)
    return key
def jobs():
    for i in [20,14,7,18,6,12,1,2,3,4,5,8,9,10,11,13,15,16,17,19,21]:
        yield f'base{i:02}',i,{},0
    for seed in range(42,47):
        for i in (20,18,21,19,4,13):
            for m,(flow,kalman,predict) in enumerate([(False,False,False),(True,False,False),(False,True,False),(True,True,True)]):
                yield f'trk{i:02}_{m}_{seed}',i,dict(seed=seed,flow=flow,kalman=kalman,predict=predict),6
        for i in (14,12,6):
            from trace_studio.domain.config import GROUPS
            for j,strategy in enumerate(GROUPS['Стратегия']['strategy'][1]):
                yield f'choice{i:02}_{j}_{seed}',i,dict(seed=seed,strategy=strategy),6
        for param,levels in dict(reaction_ms=[100,150,200,250,300],vmax_deg_s=[250,500,750],amax_deg_s2=[2500,5000,10000],end_noise_deg=[0,.15,.3],correction_ms=[40,80,120]).items():
            for value in levels:
                if value==DEFAULTS[param] and param!='reaction_ms':continue
                yield f'motor_{param}_{value}_{seed}',12,{param:value,'seed':seed},6
def summarize():
    rows=[json.loads(p.read_text(encoding="utf8")) for p in sorted(RAW.glob('*.json')) if p.name.startswith(('base','trk','choice','motor'))]
    with (HERE/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    with cf.ProcessPoolExecutor(4) as pool:
        for i,key in enumerate(pool.map(run,jobs())):
            print(i,key,flush=True)
    summarize()

