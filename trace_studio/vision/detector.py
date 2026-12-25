import cv2 as cv
import numpy as np
from functools import lru_cache
from ..render.raster import W, H, focal


# preprocess() запрашивает карты весов для периферического размытия.
# Кэш хранит четыре набора параметров, чтобы не считать карты на каждом кадре.
@lru_cache(4)
def weights(fov, radius, blur, levels):
    y, x = np.ogrid[-H//2:H//2, -W//2:W//2]
    # deg — угол между направлением на пиксель и осью камеры в градусах.
    deg = np.degrees(np.arctan(np.hypot(x, y)/focal(fov)))
    result = []
    # Для каждого масштаба возвращаем пару весов исходного и размытого изображения.
    # Чем дальше пиксель от центра, тем больше вклад размытого слоя.
    for k in (1, 3, 6)[:levels]:
        w = (np.clip((deg/radius-k*.75)/(.5*k), 0, 1)*blur).astype("float32")
        result.append((1-w, w))
    return result


# detect() передаёт RGB-кадр, настройки c и номер такта tick.
# На выходе RGB того же размера с включёнными в настройках искажениями.
def preprocess(rgb, c, tick):
    image = rgb
    if c["periphery"] and c["blur"]:
        small = rgb
        for orig, w in weights(c["fov"], c["radius"], c["blur"], c["levels"]):
            # Уменьшаем предыдущий слой вдвое и растягиваем обратно до размера кадра.
            small = cv.pyrDown(small)
            low = cv.resize(small, (W, H))
            image = cv.blendLinear(image, low, orig, w)
    if c["noise"]:
        # Одинаковые seed и tick воспроизводят тот же шум во всех трёх каналах.
        noise = np.random.default_rng([c["seed"], tick]).normal(0, c["noise"], (H, W)).astype(np.int16)
        image = cv.add(image, cv.merge([noise]*3), dtype=cv.CV_8U)
    return image


# Выделяет цели по диапазону HSV или по яркости, если передан brightness.
# Возвращает бинарную маску и список областей. Площадь фильтрует только список.
def hsv_detections(frame, lower, upper, morph=True, area_min=1, brightness=None) -> tuple[np.ndarray, list[dict]]:
    if brightness is None:
        hsv = cv.cvtColor(frame, cv.COLOR_RGB2HSV)
        if lower[0] <= upper[0]:
            mask = cv.inRange(hsv, lower, upper)
        else:
            # Диапазон оттенка пересекает границу 179 → 0, как у красного цвета.
            mask = cv.inRange(hsv, (0, *lower[1:]), upper) | cv.inRange(hsv, lower, (179, *upper[1:]))
    else:
        mask = cv.threshold(cv.cvtColor(frame, cv.COLOR_RGB2GRAY), brightness, 255, cv.THRESH_BINARY)[1]
    if morph:
        # Открытие убирает мелкие пятна, закрытие заполняет небольшие разрывы.
        kernel = np.ones((3, 3), np.uint8)
        mask = cv.morphologyEx(cv.morphologyEx(mask, cv.MORPH_OPEN, kernel), cv.MORPH_CLOSE, kernel)
    # Компонента 0 — фон. centroid хранит центр (x, y), area — число пикселей,
    # box — левый верхний угол, ширину и высоту рамки в пикселях.
    count, _, stats, centers = cv.connectedComponentsWithStats(mask)
    return mask, [dict(centroid=tuple(map(float, centers[i])), area=int(stats[i, 4]), box=tuple(map(int, stats[i, :4])))
                  for i in range(1, count) if stats[i, 4] >= area_min]


# Tracker.observe() вызывает detect() для каждого нового наблюдения.
# Возвращает обработанный кадр для оптического потока, маску для Motor
# и области для трекера. times получает длительности этапов в миллисекундах.
def detect(rgb, c, tick, times=None):
    from time import perf_counter
    start = perf_counter()
    frame = preprocess(rgb, c, tick)
    middle = perf_counter()
    mask, det = hsv_detections(frame, (c["hmin"], c["smin"], c["vmin"]), (c["hmax"], c["smax"], c["vmax"]),
                               c["morph"], c["min_area"], c["brightness"] if c["method"] != "HSV" else None)
    # Ограничиваем число кандидатов до построения матрицы сопоставления.
    if len(det) > 256:
        raise ValueError("Слишком много компонентов. Увеличьте минимальную площадь или измените порог.")
    if times is not None:
        times["vision"] = 1000*(middle-start)
        times["detection"] = 1000*(perf_counter()-middle)
    return frame, mask, det
