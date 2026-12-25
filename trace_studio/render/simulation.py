"""World coordinates use Unity pitch/yaw in degrees. Times are global seconds."""
from bisect import bisect_right
from dataclasses import dataclass
from math import atan2, cos, degrees, dist, hypot, radians, sin, sqrt
from ..io.audited_decoder import AuditedReader, AuditedDecodeError
from ..evaluation.protocols import SCENARIOS, classify_protocol, ProtocolResult


def wrap(x):
    return (x+180) % 360-180


def interpolate(pair, t, angular=False):
    ts, vs = pair
    j = bisect_right(ts, t)
    if not j or j == len(ts):
        return vs[0 if not j else -1]
    u = (t-ts[j-1])/(ts[j]-ts[j-1])
    return tuple(a+u*(wrap(b-a) if angular else b-a) for a, b in zip(vs[j-1], vs[j]))


def axes(p, y):
    p, y = radians(p), radians(y)
    c, s, a, b = cos(p), sin(p), cos(y), sin(y)
    return (a, 0, -b), (s*b, c, s*a), (c*b, -s, c*a)


def dot(a, b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def angle(v):
    x, y, z = v
    return degrees(atan2(-y, hypot(x, z))), degrees(atan2(x, z))


def ray_angle(a, b):
    return degrees(atan2(hypot(a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]), dot(a, b)))


def assess(balls, aim):
    ray = axes(*aim)[2]
    hits = []
    error = None
    for ident, v, r in balls:
        z = dot(ray, v)
        err = ray_angle(ray, v)
        error = err if error is None else min(err, error)
        d2 = dot(v, v)-z*z
        if z > 0 and d2 <= r*r:
            hits.append((z-sqrt(max(0, r*r-d2)), ident))
    return error, [i for _, i in sorted(hits)]


@dataclass
class TargetTrack:
    id: int
    start: float
    end: float
    position: tuple
    scale: tuple
    code: int
    upper_cap: bool = False

    def ball(self, t, origin, static=False):
        if not static and not (self.start <= t and (self.end < 0 or t < self.end)):
            return
        if not static and len(self.position[0]) > 1 and not self.position[0][0] <= t <= self.position[0][-1]:
            return
        p = interpolate(self.position, t)
        scale = self.scale[1][0] if static else interpolate(self.scale, t)
        r = scale[0]
        if self.upper_cap:
            # Explicit diagnostic hypothesis: base pivot and vertical half-height.
            p = (p[0], p[1]+2*scale[1]-r, p[2])
        if r > 0:
            return self.id, tuple(a-b for a, b in zip(p, origin)), r

    @property
    def sphere(self):
        return all(min(s) > 0 and max(s)-min(s) < 1e-5 for s in self.scale[1])


@dataclass
class SimulationFrame:
    time: float
    human_targets: list
    model_targets: list
    human_camera: tuple | None


class ReplaySimulation:
    def __init__(self, avro_data, duration=60.0, record=None):
        self.duration = float(duration)
        self.time = 0.
        self.tracks = {}
        self.initial = []
        self.refills = []
        self.conditional_work = False
        self.raw_checks = []
        self.kills = []
        self.hits = []
        self.misses = []
        self.record = record
        self.report = ProtocolResult("replay_only", False, "Нет записи")
        if not avro_data and not record:
            return
        if not 0 < self.duration <= 300:
            raise ValueError("Недопустимая длительность")
        self.data = d = AuditedReader(avro_data).decode()
        for o in d.objects:
            pos, _, size = o["pairs"]
            if not pos[0] or not size[0]:
                raise AuditedDecodeError("Нет координат или масштаба")
            tr = TargetTrack(o["id"], o["start"], o["end"], pos, size, o["code"])
            self.tracks[tr.id] = tr
            if tr.start == 0:
                self.initial.append(tr.id)
        self.kills = [(t, b) for t, k, _, b, *_ in d.events if k == 2 and b in self.tracks]
        self.hits = [(t, b) for t, k, _, b, *_ in d.events if k == 8 and b in self.tracks]
        self.name = SCENARIOS.get(record.task_id, "") if record else ""
        perf = record.metadata.get("performanceData") or {} if record else {}
        shots = [t for t, k, *_ in d.events if k == 13]
        misses = [t for t, k, *_ in d.events if k == 3]
        if len(shots) == perf.get("shotsTotal") and len(misses) == perf.get("missesTotal") and sorted(misses+[t for t, _ in self.hits]) == shots:
            self.misses = misses
        self.ids = set(self.tracks)
        self.ray_checks = []
        self.report = self.validate() if record else self.report

    @classmethod
    def load(cls, record):
        return cls(record.avro_data, record.metadata["duration"], record)

    def validate(self):
        if self.record is None:
            raise ValueError("Missing replay record")
        m = self.record.metadata
        if (m["analyticsVersion"], m["appVersion"], m["taskVersion"]) != ("2.1.0", "v2.1.5", None):
            return ProtocolResult("replay_only", False, "Непроверенная версия записи")
        code = classify_protocol(self.name).protocol
        if not isinstance(m.get("performanceData"), dict):
            return ProtocolResult("replay_only", False, "Отсутствует результат игрока")
        if not all(isinstance(m["performanceData"].get(k), (float, int)) for k in ("hitsTotal", "shotsTotal")):
            return ProtocolResult("replay_only", False, "Отсутствует статистика выстрелов")
        if code == "replay_only" or self.duration != 60 or not self.tracks:
            return ProtocolResult("replay_only", False, "Неизвестный профиль")
        if self.name in {"DotTS", "MiniTS", "Peektrack", "Skyclick Multi"}:
            code = "TIME"
        if code == "WORK":
            adaptive = self.name == "Fourshot Adaptive"
            if adaptive:
                # The two flat panels never receive a shot. Exclude only the audited geometry.
                panels = {a.id for a in self.tracks.values() if a.code == 10 and
                          all(dist(v, (40.5, 21.5, .05)) < 1e-4 for v in a.scale[1])}
                if len(panels) != 2 or any(i in panels for _, i in self.hits+self.kills):
                    return ProtocolResult(code, False, "Не подтверждён состав Fourshot")
                self.ids -= panels
                self.initial = [i for i in self.initial if i in self.ids]
            targets = [a for i, a in self.tracks.items() if i in self.ids]
            more = [a for a in targets if a.start > 0]
            n = len(self.kills)
            if not n or len(more) != n or self.kills[-1][0] <= 0:
                return ProtocolResult(code, False, f"{len(more)} пополнений при {n} поражениях")
            if adaptive and len(self.initial) != 4:
                return ProtocolResult(code, False, "Ожидались четыре сферы Fourshot")
            if len(self.data.camera_position[0]) != 1 or not self.initial or self.hits != self.kills:
                return ProtocolResult(code, False, "Не подтверждён статический пул")
            deaths = {i: t for t, i in self.kills}
            if len(deaths) != n or any(not a.sphere or len(a.position[0]) != 1 or (not adaptive and len(a.scale[0]) != 1) or
                                       a.end != deaths.get(i, -1) or (a.end != -1 and a.end <= a.start)
                                       for i, a in self.tracks.items() if i in self.ids):
                return ProtocolResult(code, False, "Неоднозначная геометрия или время жизни")
            created = sorted((t, a) for t, k, a, *_ in self.data.events if k == 5)
            if created != sorted((a.start, a.id) for a in self.tracks.values()) or n != m["performanceData"].get("killTotal"):
                return ProtocolResult(code, False, "Расхождение событий появления или поражения")
            if any(i not in assess(self.balls(t-1e-6), self.aim(t))[1] for t, i in self.kills):
                return ProtocolResult(code, False, "Геометрия поражений не подтверждена")
            self.refills = [(a.start-t, a.id) for a, (t, _) in zip(more, self.kills)]
            if any(not 0 <= delta <= .020 for delta, _ in self.refills):
                return ProtocolResult(code, False, "Нарушена очередь пополнения")
            if adaptive:
                self.conditional_work = True
                return ProtocolResult(code, False, f"Условный WORK · 4 сферы, {n} пополнений · размеры модели фиксированы при появлении", 1.)
            return ProtocolResult(code, True, f"{n} поражений · исходный пул {len(self.initial)}", 1.)
        notes = []
        if len(self.tracks) != (m.get("performanceData") or {}).get("targetsTotal"):
            notes.append("расхождение числа объектов")
        if code == "WINDOWS":
            # Unconfirmed geometry is excluded, never scored as a missed opportunity.
            self.ids = {a.id for a in self.tracks.values() if a.sphere and a.code == 13}
            notes.append("диагностика до конца записанного окна, таймеры не подтверждены")
            if len(self.ids) < len(self.tracks):
                notes.append(f"исключено объектов {len(self.tracks)-len(self.ids)}")
        elif self.name == "Controlstrafes" and all(a.code == 11 and all(
                dist(v, (.65, 1.45, .65)) < 1e-4 for v in a.scale[1]) for a in self.tracks.values()):
            self.raw_checks = self.check_rays()
            for a in self.tracks.values():
                a.upper_cap = True
            notes.append("Гипотеза верхней сферы капсулы · исходный центр не подтверждён · без ранжирования")
        elif any(not a.sphere for a in self.tracks.values()):
            notes.append("приближение по сферам, радиус scale.x")
        if code == "TIME":
            self.ray_checks = self.check_rays()
            if not self.ray_checks or not all(self.ray_checks):
                notes.append(
                    f"луч подтверждает {sum(self.ray_checks)} из {len(self.ray_checks)} проверяемых попаданий")
        if self.name in {"DotTS", "MiniTS", "Peektrack", "Skyclick Multi"}:
            notes.append("только удержание на общем участке, HP неизвестно")
        return ProtocolResult(code, bool(self.ids) and not notes, " · ".join(notes) or "Общая временная сетка")

    def check_rays(self):
        checks = []
        for t, i in self.hits:
            balls = self.balls(max(0, t-1e-6))
            if any(a[0] == i for a in balls):
                checks.append(i in assess(balls, self.aim(t))[1])
        return checks

    @property
    def runnable(self):
        return self.conditional_work or self.report.eligible or (self.report.protocol in ("TIME", "WINDOWS") and bool(self.ids))

    def aim(self, t):
        return tuple(wrap(x) for x in interpolate(self.data.camera_angles, t, True)[:2])

    def balls(self, t, pool=None):
        origin = interpolate(self.data.camera_position, t)
        return [v for i in (self.ids if pool is None else pool)
                if (v := self.tracks[i].ball(t, origin, pool is not None))]

    def frame(self, time=None):
        if time is not None:
            self.time = max(0., min(float(time), self.duration))
        if not self.tracks:
            return SimulationFrame(self.time, [], [], None)
        # Only the initial world is shared. Later model snapshots come from Experiment.
        initial = self.balls(0) if self.time == 0 else []
        return SimulationFrame(self.time, self.balls(self.time), initial, self.aim(self.time))

    def step(self, seconds):
        return self.frame(self.time+seconds)
