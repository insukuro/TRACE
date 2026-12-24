from ..render.raster import H, W
from ..vision.tracking import advance, delta
from itertools import permutations
from random import Random
import math


def smoothstep5(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 10*u**3 - 15*u**4 + 6*u**5


def minimum_transition_time(distance_deg: float, vmax_deg_s: float, amax_deg_s2: float) -> float:
    vmax_time = 1.875 * distance_deg / vmax_deg_s
    accel_time = math.sqrt(5.774 * distance_deg / amax_deg_s2)
    return max(vmax_time, accel_time)


class HumanLikeController:
    def __init__(self, reaction_ms=200, vmax_deg_s=500, amax_deg_s2=5000,
                 correction_ms=80, seed=42):
        self.reaction_ms = reaction_ms
        self.vmax_deg_s = vmax_deg_s
        self.amax_deg_s2 = amax_deg_s2
        self.correction_ms = correction_ms
        self.seed = seed

    def command(self, distance_deg: float, elapsed_s: float) -> float:
        duration = minimum_transition_time(distance_deg, self.vmax_deg_s, self.amax_deg_s2)
        reaction = self.reaction_ms / 1000
        if elapsed_s < reaction:
            return 0.0
        if duration == 0:
            return 1.0
        u = (elapsed_s - reaction) / duration
        return smoothstep5(u)


def choose(tracks, aim, c):
    def distance(a):
        return math.hypot(*delta(a["pos"], aim))

    def cost(start, a):
        return c["fitts_a"]+c["fitts_b"]*math.log2(1+math.hypot(*delta(a["pos"], start))/a["width"])

    method = c["strategy"]
    if method == "Маршрут":
        options = sorted(tracks, key=distance)[:5]
        return min(permutations(options, min(3, len(options))),
                   key=lambda seq: sum(cost(p, a) for p, a in zip([aim]+[b["pos"] for b in seq], seq)))
    key = {"FIFO": lambda a: (a["first"], distance(a), a["id"]),
           "Фиттс": lambda a: cost(aim, a), "Ближайшая": distance,
           "По движению": lambda a: math.hypot(*delta(a["future"], aim))+.1*math.hypot(*a["vel"])}[method]
    return (min(tracks, key=key),)


class Motor:
    """Receives observed tracks only. No replay or world state."""

    def __init__(self, c, tracking):
        self.c = c
        self.rng = Random(c["seed"])
        self.aim = (0., 0.)
        self.velocity = (0., 0.)
        self.tracking = tracking
        self.target = None
        self.last_shot = -10
        self.route = []
        self.ready = 0.
        self.end = 0.
        self.seen = 0.
        self.state = "Ожидание"
        self.search_sign = 1
        self.last_velocity = (0., 0.)
        self.returning = False

    def plan(self, t, goal, delay):
        c = self.c
        self.start = self.aim
        self.offset = tuple(x+self.rng.gauss(0, c["end_noise_deg"]) for x in delta(goal, self.start))
        self.ready = t+delay
        self.duration = minimum_transition_time(math.hypot(
            *self.offset), c["vmax_deg_s"], min(c["amax_deg_s2"], c["brake"]))
        self.end = self.ready+self.duration

    def pursue(self, t, a):
        """Look for unseen objects using only elapsed time, FOV and prior observations."""
        c = self.c
        speed = c["vmax_deg_s"]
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
                err = delta(a["future"], self.aim)
                desired = tuple(x*15 for x in err)
        elif self.target is not None and t-self.seen <= memory:
            self.state = "Краткая потеря"
            if c["predict"]:
                desired = self.last_velocity
        elif t >= c["reaction_ms"]/1000:
            # One field of view takes at least 1/3 s. Braking starts at first detection.
            self.state = "Поиск"
            sweep = min(210., 3*c["fov"], math.sqrt(.5*c["fov"]*c["brake"]))
            desired = (-self.aim[0]*4, self.search_sign*sweep)
        factor = min(1., speed/max(.001, math.hypot(*desired)))
        desired = tuple(x*factor for x in desired)
        braking = sum(x*(y-x) for x, y in zip(self.velocity, desired)) < 0
        accel = c["brake"] if braking else c["amax_deg_s2"]
        dv = tuple(x-y for x, y in zip(desired, self.velocity))
        gain = min(1., accel/120/max(.001, math.hypot(*dv)))
        self.velocity = tuple(x+y*gain for x, y in zip(self.velocity, dv))
        self.aim = advance(self.aim, self.velocity, 1/120)

    def tick(self, t, tracks, mask, fresh):
        c = self.c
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
                delay = max(0, self.rng.gauss(c["reaction_ms"], c["jitter_ms"]))/1000
                self.plan(t, a["future"], delay)
                self.returning = False
        if a:
            self.seen = t
            self.route[0] = a["future"]
        if self.tracking:
            self.pursue(t, a)
            return False
        if not a:
            # Lost every candidate. Recenter, then sweep if the neutral view stays empty.
            if t-self.seen <= max(c["tracking_loss_ms"], c["reaction_ms"])/1000:
                return False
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
        if fresh and t >= self.end and t-self.last_shot >= c["shot_min_interval_ms"]/1000:
            x, y, w, h = a["box"]
            if x <= W//2 < x+w and y <= H//2 < y+h and mask[H//2, W//2]:
                self.last_shot = t
                return True
            self.plan(t, a["future"], c["correction_ms"]/1000)
        self.aim = advance(self.start, self.offset, smoothstep5((t-self.ready)/max(1e-8, self.duration)))
        return False

    def feedback(self, hit, t):
        if hit:
            self.target = None
            self.route = []
        elif self.route:
            self.plan(t, self.route[0], self.c["correction_ms"]/1000)
