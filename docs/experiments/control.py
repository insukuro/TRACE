from reproduce import *
from trace_studio.render.simulation import dot
def check():
 s=sim(4)
 t=30.306936264038086
 ray=axes(*s.aim(t))[2]
 print([(i,((dot(v,v)-dot(v,ray)**2)**.5)/r) for i,v,r in s.balls(t)],flush=True)
 for seed in range(42,47):
    for i in [20,19]:
        run((f'control{i}_{seed}',i,dict(seed=seed,flow=False,kalman=False,predict=True),6))
 a=sim(20)
 old=json.load(gzip.open(RAW/'base20.json.gz'))[:720]
 b=Experiment(a,DEFAULTS.copy())
 for _ in old:b.tick()
 print('identical',sum(all(x[k]==json.loads(json.dumps(y[k])) for k in ('aim','tracks','model_in','valid')) for x,y in zip(old,b.frames)))
if __name__=='__main__':check()
