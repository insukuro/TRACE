from vision_trials import *
import csv
out=HERE.parent/'figures'
out.mkdir(exist_ok=True)
for p in sorted(RAW.glob('vision*.csv')):
 for a in csv.DictReader(p.open(encoding='utf-8-sig')):
    if a['factor']!='radius' or json.loads(a['variant'])['radius']!=3 or int(a['tp'])>=int(a['visible']):continue
    i=int(a['index']);k=int(a['tick']);s=sim(i);t=k/120
    rgb,truth=render(s.balls(t),s.aim(t),DEFAULTS,True)
    masks=[detect(rgb,DEFAULTS|dict(radius=v),k)[1] for v in [3,10]]
    if np.count_nonzero(masks[1])>np.count_nonzero(masks[0]) and len(detect(rgb,DEFAULTS|dict(radius=10),k)[2])>int(a['det']):
        print(a,truth)
        for j,img in enumerate([rgb]+[cv2.cvtColor(m,cv2.COLOR_GRAY2RGB) for m in masks]):
            cv2.imwrite(str(out/f'miss{j}.png'),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
        quit()
