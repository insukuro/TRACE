from ..render.raster import H, W
from ..vision.tracking import advance, delta
from itertools import permutations
from random import Random
import math


# Возвращает долю пути от 0 до 1 по доле времени u.
# На старте и в конце движения скорость и ускорение равны нулю.
def smoothstep5(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 10*u**3 - 15*u**4 + 6*u**5


# Motor.plan() и HumanLikeController.command() получают отсюда длительность в секундах.
# Коэффициенты взяты из пиков скорости и ускорения smoothstep5.
# Чтобы выполнить оба ограничения, выбираем большее из двух времён.
def minimum_transition_time(distance_deg: float, vmax_deg_s: float, amax_deg_s2: float) -> float:
    vmax_time = 1.875 * distance_deg / vmax_deg_s
    accel_time = math.sqrt(5.774 * distance_deg / amax_deg_s2)
    return max(vmax_time, accel_time)


# Упрощённая модель одного движения для отдельной проверки профиля скорости.
# В основном цикле Experiment управлением занимается класс Motor.
class HumanLikeController:
    def __init__(self, reaction_ms=200, vmax_deg_s=500, amax_deg_s2=5000,
                 correction_ms=80, seed=42):
        # Задержка реакции задана в мс, пределы скорости и ускорения — в °/с и °/с².
        self.reaction_ms = reaction_ms
        self.vmax_deg_s = vmax_deg_s
        self.amax_deg_s2 = amax_deg_s2
        # Эти параметры сохраняются для конфигурации, command() их не использует.
        self.correction_ms = correction_ms
        self.seed = seed

    # По расстоянию в градусах и времени с появления цели возвращает долю пути.
    # До окончания реакции движение ещё не началось.
    def command(self, distance_deg: float, elapsed_s: float) -> float:
        duration = minimum_transition_time(distance_deg, self.vmax_deg_s, self.amax_deg_s2)
        reaction = self.reaction_ms / 1000
        if elapsed_s < reaction:
            return 0.0
        if duration == 0:
            return 1.0
        u = (elapsed_s - reaction) / duration
        return smoothstep5(u)


# Motor.tick() передаёт непустой список треков, текущие углы aim и настройки c.
# Возвращает кортеж целей в порядке обхода. Первая становится активной.
def choose(tracks, aim, c):
    # Угловое расстояние от прицела до наблюдаемого центра цели.
    def distance(a):
        return math.hypot(*delta(a["pos"], aim))

    # Закон Фиттса оценивает время перевода прицела по расстоянию и ширине цели.
    def cost(start, a):
        return c["fitts_a"]+c["fitts_b"]*math.log2(1+math.hypot(*delta(a["pos"], start))/a["width"])

    method = c["strategy"]
    if method == "Маршрут":
        # Среди пяти ближайших целей перебираем маршруты длиной до трёх.
        # Побеждает последовательность с минимальной суммой времён переходов.
        options = sorted(tracks, key=distance)[:5]
        return min(permutations(options, min(3, len(options))),
                   key=lambda seq: sum(cost(p, a) for p, a in zip([aim]+[b["pos"] for b in seq], seq)))
    # FIFO отдаёт приоритет ранним наблюдениям. Стратегия по движению
    # учитывает расстояние до прогнозируемой позиции и скорость цели.
    key = {"FIFO": lambda a: (a["first"], distance(a), a["id"]),
           "Фиттс": lambda a: cost(aim, a), "Ближайшая": distance,
           "По движению": lambda a: math.hypot(*delta(a["future"], aim))+.1*math.hypot(*a["vel"])}[method]
    return (min(tracks, key=key),)


class Motor:
    """Receives observed tracks only. No replay or world state."""

    def __init__(self, c, tracking):
        # Experiment передаёт настройки c и признак непрерывного сопровождения tracking.
        # Локальный генератор делает разброс реакции и движений воспроизводимым.
        self.c = c
        self.rng = Random(c["seed"])
        # aim — углы камеры (pitch, yaw) в градусах, velocity — их скорость в °/с.
        self.aim = (0., 0.)
        self.velocity = (0., 0.)
        self.tracking = tracking
        # target хранит ID выбранного трека. route хранит точки маршрута для отображения.
        self.target = None
        self.last_shot = -10
        self.route = []
        # Время в секундах от начала опыта. ready — конец реакции, end — конец
        # перехода, seen — последний такт, на котором цель была доступна.
        self.ready = 0.
        self.end = 0.
        self.seen = 0.
        self.state = "Ожидание"
        # search_sign задаёт сторону поиска. last_velocity помогает при краткой потере цели.
        self.search_sign = 1
        self.last_velocity = (0., 0.)
        self.returning = False

    # tick() и feedback() вызывают plan() для нового движения или коррекции.
    # Метод записывает параметры перехода к goal после задержки delay в секундах.
    # Само положение прицела обновляет tick().
    def plan(self, t, goal, delay):
        c = self.c
        self.start = self.aim
        # К угловому смещению добавляем погрешность конечной точки по каждой оси.
        self.offset = tuple(x+self.rng.gauss(0, c["end_noise_deg"]) for x in delta(goal, self.start))
        self.ready = t+delay
        self.duration = minimum_transition_time(math.hypot(
            *self.offset), c["vmax_deg_s"], min(c["amax_deg_s2"], c["brake"]))
        self.end = self.ready+self.duration

    # tick() передаёт текущий трек a или None. Метод обновляет скорость,
    # углы камеры и состояние поиска либо сопровождения за один такт.
    def pursue(self, t, a):
        """Look for unseen objects using only elapsed time, FOV and prior observations."""
        c = self.c
        speed = c["vmax_deg_s"]
        # memory — сколько секунд после потери цели можно использовать её скорость.
        memory = c["tracking_loss_ms"] / 1000
        desired = (0., 0.)
        if a is not None:
            self.last_velocity = a["vel"]
            if abs(a["vel"][1]) > 1:
                self.search_sign = 1 if a["vel"][1] > 0 else -1
            if t < self.ready:
                self.state = "Реакция"
            else:
                self.state = "Сопровождение"
                # Чем дальше прогнозируемая позиция, тем выше запрошенная скорость desired.
                err = delta(a["future"], self.aim)
                desired = tuple(x*15 for x in err)
        elif self.target is not None and t-self.seen <= memory:
            self.state = "Краткая потеря"
            if c["predict"]:
                desired = self.last_velocity
        elif t >= c["reaction_ms"]/1000:
            # На поворот на ширину поля зрения отводим минимум треть секунды.
            self.state = "Поиск"
            # Ограничиваем скорость обзора по полю зрения и возможностям торможения.
            sweep = min(210., 3*c["fov"], math.sqrt(.5*c["fov"]*c["brake"]))
            desired = (-self.aim[0]*4, self.search_sign*sweep)
        # Сначала ограничиваем модуль скорости, сохраняя направление движения.
        factor = min(1., speed/max(.001, math.hypot(*desired)))
        desired = tuple(x*factor for x in desired)
        # Если изменение скорости направлено против движения, используем лимит торможения.
        braking = sum(x*(y-x) for x, y in zip(self.velocity, desired)) < 0
        accel = c["brake"] if braking else c["amax_deg_s2"]
        dv = tuple(x-y for x, y in zip(desired, self.velocity))
        # За один такт скорость может измениться максимум на accel / 120.
        gain = min(1., accel/120/max(.001, math.hypot(*dv)))
        self.velocity = tuple(x+y*gain for x, y in zip(self.velocity, dv))
        self.aim = advance(self.aim, self.velocity, 1/120)

    # Experiment.tick() вызывает метод 120 раз в секунду. tracks и mask приходят
    # из Tracker.observe(), fresh отмечает новый кадр CV. Метод обновляет aim
    # и возвращает True только при команде выстрела. Попадание проверяет Experiment.
    def tick(self, t, tracks, mask, fresh):
        c = self.c
        # Ищем выбранный ID среди видимых треков, чтобы не менять цель на каждом кадре.
        a = next((x for x in tracks if x["id"] == self.target), None)
        if not a:
            if self.target and t-self.seen <= c["tracking_loss_ms"]/1000 and (not self.tracking or not tracks):
                if self.tracking:
                    self.pursue(t, None)
                return False
            self.target = None
            self.route = []
            if tracks:
                seq = choose(tracks, self.aim, c)
                a = seq[0]
                self.route = [x["future"] for x in seq]
                self.target = a["id"]
                # Реакция с разбросом jitter_ms. Переводим миллисекунды в секунды.
                delay = max(0, self.rng.gauss(c["reaction_ms"], c["jitter_ms"]))/1000
                self.plan(t, a["future"], delay)
                self.returning = False
        if a:
            self.seen = t
            self.route[0] = a["future"]
        if self.tracking:
            # В режиме TIME нужно удерживать цель под прицелом. Выстрелов нет.
            self.pursue(t, a)
            return False
        if not a:
            # Когда цели исчезли, ждём на случай краткого пропуска детекции.
            if t-self.seen <= max(c["tracking_loss_ms"], c["reaction_ms"])/1000:
                return False
            # Один раз планируем возврат к центру. Через 0,25 с после него начинаем обзор.
            if not self.returning:
                self.start = self.aim
                self.offset = delta((0., 0.), self.start)
                self.ready = t
                self.duration = minimum_transition_time(math.hypot(*self.offset), c["vmax_deg_s"],
                                                        min(c["amax_deg_s2"], c["brake"]))
                self.end = t+self.duration
                self.velocity = (0., 0.)
                self.returning = True
            self.state = "Поиск"
            if t <= self.end+.25:
                self.aim = advance(self.start, self.offset, smoothstep5(
                    (t-self.ready)/max(self.duration, 1e-8)))
            else:
                self.pursue(t, None)
            return False
        if t < self.ready:
            self.state = "Реакция"
            return False
        self.state = "Наведение"
        # Стреляем только по новому кадру после завершения движения и паузы между выстрелами.
        if fresh and t >= self.end and t-self.last_shot >= c["shot_min_interval_ms"]/1000:
            x, y, w, h = a["box"]
            # Центр экрана должен попасть и в рамку трека, и в ненулевой пиксель маски.
            if x <= W//2 < x+w and y <= H//2 < y+h and mask[H//2, W//2]:
                self.last_shot = t
                return True
            # Если центр ещё вне цели, планируем коррекцию с отдельной задержкой.
            self.plan(t, a["future"], c["correction_ms"]/1000)
        self.aim = advance(self.start, self.offset, smoothstep5((t-self.ready)/max(1e-8, self.duration)))
        return False

    # После выстрела Experiment передаёт результат геометрической проверки.
    # При попадании освобождаем цель, при промахе уточняем движение к первой точке.
    def feedback(self, hit, t):
        if hit:
            self.target = None
            self.route = []
        elif self.route:
            self.plan(t, self.route[0], self.c["correction_ms"]/1000)
