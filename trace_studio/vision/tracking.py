from math import hypot, atan, degrees, dist
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..render.raster import axes, unproject, focal
from ..render.simulation import wrap
from .detector import detect


# Трекер и Motor используют разность углов (pitch, yaw) в градусах.
# wrap выбирает короткий поворот по горизонтали при переходе через ±180°.
def delta(a, b):
    return (a[0]-b[0], wrap(a[1]-b[1]))


# Возвращает положение через t секунд при угловой скорости v в градусах/с.
# Motor также передаёт сюда полное смещение и долю пройденного пути.
def advance(p, v, t):
    return (p[0]+v[0]*t, wrap(p[1]+v[1]*t))


# Возвращает пары индексов (строка, столбец) без повторений.
# Tracker связывает прежние треки с детекциями, Experiment — эталон с треками.
def match(cost, limit):
    if not len(cost) or not len(cost[0]):
        return []
    matrix = np.asarray(cost)
    # Стоимость выше limit заменяем большим штрафом и отбрасываем такие пары после назначения.
    rows, cols = linear_sum_assignment(np.where(matrix <= limit, matrix, 1e6))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if matrix[i, j] <= limit]


# Для двух серых кадров оценивает сдвиг каждого трека методом Лукаса — Канаде.
# Результат — словарь ID → (dx, dy) в пикселях только для надёжных оценок.
def optical_flow(before, after, tracks):
    if before is None or not tracks:
        return {}
    points = []
    for tr in tracks:
        x, y, w, h = tr["box"]
        # Берём середины четырёх сторон рамки, где обычно есть контрастная граница.
        points.extend([(x, y+h/2), (x+w, y+h/2), (x+w/2, y), (x+w/2, y+h)])
    a = np.asarray(points, dtype=np.float32)
    opts: dict = dict(winSize=(15, 15), maxLevel=2, criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 12, .02))
    # Проводим точки вперёд и обратно. Оба прохода должны пройти успешно,
    # а ошибка возврата в исходный кадр должна быть меньше пикселя.
    b, ok, _ = cv.calcOpticalFlowPyrLK(before, after, a, None, **opts)
    check, back, _ = cv.calcOpticalFlowPyrLK(after, before, b, None, **opts)
    valid = (ok[:, 0]*back[:, 0] > 0) & (np.linalg.norm(a-check, axis=1) < 1)
    result = {}
    for i, tr in enumerate(tracks):
        # Из четырёх точек трека нужны хотя бы две. Медиана снижает влияние выбросов.
        sl = slice(4*i, 4*i+4)
        offsets = (b-a)[sl][valid[sl]]
        if len(offsets) >= 2:
            result[tr["id"]] = tuple(map(float, np.median(offsets, axis=0)))
    return result


# Хранит историю наблюдений одной симуляции. ID выдаются по изображению.
class Tracker:
    def __init__(self, c):
        # c — настройки опыта. tracks включает и временно потерянные цели.
        self.c = c
        self.tracks: list[dict] = []
        # serial выдаёт новые ID, previous хранит прошлый серый кадр, filters — состояния Калмана по ID.
        self.serial = 0
        self.previous = None
        self.filters = {}

    # observe() передаёт трек, измеренные углы p и интервал dt в секундах.
    # Фильтр Калмана возвращает уточнённые углы и угловую скорость.
    def filter(self, tr, p, dt):
        key = tr["id"]
        if key not in self.filters:
            # Первое измерение задаёт положение. Начальная скорость неизвестна,
            # поэтому её дисперсия больше дисперсии углов.
            self.filters[key] = (np.array([*p, 0., 0.]), np.diag([.01, .01, 100., 100.]))
            return p, (0., 0.)
        # x = (pitch, yaw, скорость pitch, скорость yaw), cov — ковариация ошибки оценки.
        # Матрица f прогнозирует движение с постоянной скоростью за dt.
        x, cov = self.filters[key]
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        x = f@x
        cov = f@cov@f.T+np.diag([.001, .001, 4., 4.])
        # Коэффициент Калмана k определяет, насколько измерение скорректирует прогноз.
        k = cov[:, :2]@np.linalg.inv(cov[:2, :2]+.005*np.eye(2))
        x += k@delta(p, x)
        self.filters[key] = (x, cov-k@cov[:2])
        return tuple(map(float, x[:2])), tuple(map(float, x[2:]))

    # Experiment.observe() передаёт RGB, углы камеры aim и номер такта.
    # Возвращает видимые сейчас треки live и маску. История остаётся в self.tracks.
    def observe(self, rgb, aim, tick):
        c = self.c
        t = tick/120
        from time import perf_counter
        self.times = {}
        image, mask, det = detect(rgb, c, tick, self.times)
        start = perf_counter()
        # f — фокусное расстояние в пикселях, basis — оси камеры.
        # unproject переводит центр рамки из пикселей в углы с учётом поворота камеры.
        f = focal(c["fov"])
        basis = axes(*aim)
        coords = [unproject(d["centroid"][0], d["centroid"][1], basis, f) for d in det]
        # Сохраняем трек минимум до следующего кадра CV, даже при нулевой памяти.
        old = [a for a in self.tracks if t-a["last"] <= max(1/60+1e-8, c["tracking_loss_ms"]/1000)]
        flow = {}
        if c["flow"]:
            gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
            # Поток связывает соседние кадры, поэтому пропускаем давно потерянные цели.
            flow = optical_flow(self.previous, gray, [a for a in old if t-a["last"] < .018])
            self.previous = gray
        self.times["flow"] = 1000*(perf_counter()-start)
        start = perf_counter()
        # Для каждого старого ID прогнозируем, где его искать на текущем кадре.
        expected = []
        for a in old:
            if a["id"] in flow:
                off = flow[a["id"]]
                x, y = a["centroid"]
                p = unproject(x+off[0], y+off[1], basis, f)
                estimate = advance(a["pos"], a["vel"], t-a["last"])
                # Похожие контуры могут поменяться местами, хотя поток покажет нулевой сдвиг.
                # При пересечении целей сравниваем поток с прогнозом по угловой скорости.
                residual = hypot(*delta(p, estimate))
                shared = residual > a["width"]/2 and any(
                    b is not a and b["last"] == a["last"] and
                    dist(a["centroid"], b["centroid"]) < 7+(a["box"][2]+b["box"][2])/2
                    for b in old)
                if residual <= 4 and not shared:
                    expected.append(p)
                else:
                    # При неоднозначном сдвиге или расхождении свыше 4° берём прогноз.
                    flow.pop(a["id"])
                    expected.append(estimate)
            else:
                expected.append(advance(a["pos"], a["vel"], t-a["last"]))
        # Стоимость — угловое расстояние в градусах. paired связывает индекс детекции
        # с прежним треком, если расстояние не превышает 4°.
        paired = {j: old[i] for i, j in match([[hypot(*delta(p, q)) for p in coords] for q in expected], 4.)}
        live = []
        for j, (d, p) in enumerate(zip(det, coords)):
            prev: dict | None = paired.get(j)
            # Детекция без подходящего трека получает новый ID.
            if prev is None:
                self.serial += 1
                prev = dict(id=self.serial, first=t, last=t, pos=p, vel=(0., 0.))
            dt = max(1/60, t-prev["last"])
            if c["kalman"]:
                p, v = self.filter(prev, p, dt)
            else:
                # Без Калмана смешиваем 60% прежней скорости и 40% измеренной.
                v = tuple(.6*a+.4*b/dt for a, b in zip(prev["vel"], delta(p, prev["pos"])))
            # future — точка наведения с упреждением lead в мс. width — угловая ширина цели.
            future = advance(p, v, c["lead"]/1000) if c["predict"] else p
            live.append(dict(**d, id=prev["id"], first=prev["first"], last=t, pos=p, vel=v, future=future,
                        width=degrees(2*atan(d["box"][2]/2/f)), flow=flow.get(prev["id"])))
        # Потерянные треки можно узнать повторно, но Motor получает только live.
        self.tracks = live+[a for a in old if a not in paired.values() and t-a["last"] <=
                            c["tracking_loss_ms"]/1000]
        if self.filters:
            keep = {a["id"] for a in self.tracks}
            self.filters = {k: v for k, v in self.filters.items() if k in keep}
        self.times["tracking"] = 1000*(perf_counter()-start)
        return live, mask
