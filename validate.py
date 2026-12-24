import scan as s
import numpy as np
import csv
with open('geometry.csv', 'w', newline='') as h:
    w = csv.writer(h)
    w.writerow('scenario time event object distance_scale nearest_ms'.split())
    for i in [13, 11, 5, 3]:
        f, j, t, x, u, y = s.get(i)
        o = {r[0]: r for r in [s.target() for _ in range(s.start(i))]}
        ev = list(s.events())
        err = []
        for tm, k, a, b in ev:
            if k != 8 or b not in o:
                continue
            v = o[b][3][0][1].astype(float) - x[0]
            idx = np.abs(u - tm).argmin()
            pitch, yaw, _ = np.radians(y[idx].astype(float))
            cos = np.cos(pitch)
            ray = np.array(
                [cos * np.sin(yaw), -np.sin(pitch), cos * np.cos(yaw)])
            assert ray @ v > 0
            e = np.linalg.norm(np.cross(ray, v)) / o[b][3][2][1][0]
            err.append(e)
            w.writerow([i + 1, tm, k, b, e, 1000 * (u[idx] - tm)])
        print(
            i, len(err), np.percentile(
                err, [
                    50, 90]), sum(
                np.array(err) <= 1), sum(
                    np.array(err) <= .5))
