"""Fixed step experiment. Immutable snapshots allow arbitrary read-only seeks."""
from math import dist
from time import perf_counter
from statistics import mean
from collections import Counter
import numpy as np
from ..render.raster import render
from ..render.simulation import assess
from ..motion.controller import Motor
from ..vision.tracking import Tracker, match
from .metrics import work_metrics


def percentage(n, d):
    return 100*n/d if d else None


def avg(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def holding(frames, key):
    prev = False
    losses = 0
    gap = None
    waits = []
    count = 0
    for i, f in enumerate(frames):
        if not f["valid"]:
            gap = None
            prev = False
            continue
        inside = f[key]
        count += int(inside)
        if prev and not inside:
            losses += 1
            gap = i
        if gap is not None and inside:
            waits.append((i-gap)/.12)
            gap = None
        prev = inside
    return count, losses, avg(waits)


class Experiment:
    def __init__(self, sim, c):
        if not sim.runnable:
            raise ValueError(sim.report.reason)
        self.sim = sim
        self.c = c.copy()
        self.mode = sim.report.protocol
        self.limit = 120*(c["timeout"] if self.mode == "WORK" else 60)
        self.motor = Motor(c, self.mode == "TIME")
        self.tracker = Tracker(c)
        self.pool = list(sim.initial)
        self.pending = []
        self.hits = {}
        self.shots = []
        self.contacts = {}
        self.reactions = []
        self.transitions = []
        self.last_target = None
        self.windows_end = {}
        self.switches = []
        self.windows = set()
        self.frames = []
        self.conflicts = 0
        self.ambiguous = False
        self.counts = Counter()
        self.links = {}
        self.done = False
        self.current = []
        self.mask = None

    # На такте CV получаем изображение с камеры модели и обновляем self.current и self.mask.
    # Эталонные цели visible нужны для оценки качества трекинга и смен ID.
    def observe(self, balls, tick):
        start = perf_counter()
        rgb, visible = render(balls, self.motor.aim, self.c, True)
        self.raster_ms = 1000*(perf_counter()-start)
        self.current, self.mask = self.tracker.observe(rgb, self.motor.aim, tick)
        self.latency = 1000*(perf_counter()-start)
        ids = list(visible)
        pairs = match([[dist(v[:2], a["centroid"])/v[2] for a in self.current] for v in visible.values()], 1)
        self.counts.update({"tp": len(pairs), "det": len(self.current), "visible": len(ids)})
        self.selected = None
        self.observed = {}
        for i, j in pairs:
            k = ids[i]
            tr = self.current[j]["id"]
            self.observed[tr] = k
            if k in self.links and self.links[k] != tr:
                self.counts["switch"] += 1
                self.switches.append((tick, k, self.links[k], tr))
            self.links[k] = tr

    def tick(self):
        sim = self.sim
        k = len(self.frames)
        t = k/120
        work = self.mode == "WORK"
        human = sim.balls(t) if t < 60 else []
        if work:
            while self.pending and self.pending[0][0] <= t:
                _, ident = self.pending.pop(0)
                self.pool.append(ident)
                balls = sim.balls(t, self.pool)
                if any(dist(p, balls[-1][1]) <= r+balls[-1][2] for _, p, r in balls[:-1]):
                    self.conflicts += 1
            balls = sim.balls(t, self.pool)
        else:
            balls = [b for b in human if b[0] not in self.hits]
            self.windows.update(i for i, _, _ in balls)
            if self.mode == "WINDOWS":
                for i, _, _ in human:
                    self.windows_end[i] = t
        aim = self.motor.aim
        # Физика и контроллер работают на 120 Гц, камера обновляется через такт на 60 Гц.
        fresh = k % 2 == 0
        if fresh:
            self.observe(balls, k)
        he, hi = assess(human, sim.aim(t))
        me, mi = assess(balls, aim)
        if self.mode == "WINDOWS":
            for i in mi:
                self.contacts.setdefault(i, t-sim.tracks[i].start)
        # Motor получает наблюдения и маску. Его ответ — команда выстрела.
        # mi хранит цели под прицелом до обновления углов для следующего такта.
        fire = self.motor.tick(t, self.current, self.mask, fresh)
        target = self.motor.target
        if target and target != self.last_target:
            self.reactions.append((t, 1000*(self.motor.ready-t)))
            self.transitions.append(dict(start=t, track=target, reaction_ms=self.reactions[-1][1], attempts=0))
        self.last_target = target
        snap: dict = dict(aim=aim, state=self.motor.state, pool=list(self.pool) if work else [i for i, _, _ in balls],
                    tracks=self.current, route=list(self.motor.route), target=target,
                    valid=bool(human), human_error=he, model_error=me, human_in=bool(hi), model_in=bool(mi),
                    selected_in=self.observed.get(target) in mi, latency=self.latency if fresh else None)
        if fresh:
            snap["timings"] = {"render": self.raster_ms, **self.tracker.times}
        if fire:
            self.shots.append((t, bool(mi)))
            self.transitions[-1]["attempts"] += 1
            self.transitions[-1]["last_shot"] = t
            if mi:
                self.transitions[-1]["hit"] = mi[0]
            self.motor.feedback(bool(mi), t)
            if mi:
                ident = mi[0]
                self.hits[ident] = t
                if work:
                    delay, next_id = sim.refills[len(self.hits)-1]
                    self.pending.append((t+delay, next_id))
                    centers = {i: p for i, p, _ in balls}
                    self.ambiguous |= any(dist(centers[ident], centers[i]) < 1e-6 for i in mi[1:])
                    self.pool.remove(ident)
                self.current = []
        snap["hits"] = len(self.hits)
        self.frames.append(snap)
        self.done = len(self.frames) >= self.limit or (work and len(self.hits) == len(sim.kills))

    def result(self) -> dict:
        s = self.sim
        f = self.frames
        mode = self.mode
        eligible = s.report.eligible and not self.ambiguous
        reason = s.report.reason
        coverage = 1.
        stats = {}
        rows = {}
        windows = []
        status = "OK" if eligible else "Диагностика"
        if mode == "WORK":
            n = len(s.kills)
            th = s.kills[-1][0]
            tm = max(self.hits.values()) if len(self.hits) == n else None
            stats = work_metrics(th, tm or self.c["timeout"], n, len(self.hits), n, n)
            if s.conditional_work:
                stats = {}
            if tm is None:
                reason += f" · выполнено {len(self.hits)}/{n}"
                status = "DNF"
                eligible = False
            if self.ambiguous:
                reason += " · неоднозначное пересечение"
                if tm is not None:
                    status = "Неоднозначно"
                stats = {}
            rows["Поражено"] = [n, len(self.hits)]
            rows["Время объёма, с"] = [th, tm]
            rows["Темп, целей/с"] = [n/th, n/tm if tm else None]
            stats["Совпадение ID, %"] = percentage(len(set(self.hits) & {i for _, i in s.kills}), n)
            stats["Конфликты"] = self.conflicts
        elif mode == "TIME":
            valid = sum(a["valid"] for a in f)
            coverage = valid/7200
            h, m = [holding(f, key) for key in ("human_in", "model_in")]
            rows["Удержание, с"] = [h[0]/120, m[0]/120]
            rows["Удержание, %"] = [percentage(h[0], valid), percentage(m[0], valid)]
            rows["Потери"] = [h[1], m[1]]
            rows["Повторный захват, мс"] = [h[2], m[2]]
            if s.raw_checks:
                stats["Исходный центр · луч, %"] = percentage(sum(s.raw_checks), len(s.raw_checks))
            stats["Подтверждено лучом, %"] = percentage(sum(s.ray_checks), len(s.ray_checks))
            acquired = next((i for i, x in enumerate(f) if x["tracks"]), None)
            stats["Первое обнаружение, с"] = acquired/120 if acquired is not None else None
            stats["Поиск, с"] = sum(x["state"] == "Поиск" for x in f)/120
            if acquired is None:
                eligible = False
                status = "Нет детекций"
                reason += " · проверьте цвет, пороги и площадь детекции"
            stats["Удержание выбранного ID, с"] = sum(a["selected_in"] for a in f)/120
            if not valid:
                eligible = False
                status = "Нет данных"
        else:
            recorded = {}
            for t, i in s.hits:
                if i in self.windows:
                    recorded.setdefault(i, t)
            killed = {i for _, i in s.kills}
            for i, track in s.tracks.items():
                if i not in self.windows:
                    state = "Геометрия исключена"
                elif i in killed:
                    state = "Усечено игроком"
                elif track.end < 0:
                    state = "Конец записи"
                else:
                    state = "Причина не подтверждена"
                windows.append(dict(id=i, start=track.start, end=track.end if track.end >= 0 else None,
                                    observed_until=self.windows_end.get(i), state=state,
                                    human=recorded.get(i), model=self.hits.get(i),
                                    first_contact_s=self.contacts.get(i)))
            coverage = len(self.windows)/len(s.tracks)
            stats["Окон без зарегистрированного исхода"] = len(self.windows-recorded.keys())
            stats["Покрытие объектов, %"] = coverage*100
            stats["Усечено игроком"] = len({i for _, i in s.kills} & self.windows)
            rows["Попадания в записанных окнах"] = [len(recorded), len(self.hits)]
            rows["Контакты, % окон"] = [percentage(len(a), len(self.windows)) for a in (recorded, self.hits)]
            rows["Первое попадание, с"] = [avg(t-s.tracks[i].start for i, t in a.items())
                                           for a in (recorded, self.hits)]
            stats["Окон с геометрией"] = len(self.windows)
            stats["Успел к попаданию игрока"] = sum(
                i in recorded and t <= recorded[i] for i, t in self.hits.items())
            stats["Первый контакт луча, с"] = avg(self.contacts.values())
        if mode != "TIME":
            perf = s.record.metadata["performanceData"]
            rows["Точность, %"] = [percentage(perf["hitsTotal"], perf["shotsTotal"]),
                                   percentage(len(self.hits), len(self.shots))]
        if mode == "WORK":
            human_error = avg(assess(s.balls(i/120), s.aim(i/120))[0] for i in range(round(120*s.kills[-1][0])))
        else:
            human_error = avg(x["human_error"] for x in f)
        rows["Ошибка до ближайшей цели, °"] = [human_error, avg(x["model_error"] for x in f)]
        if self.ambiguous:
            stats.pop("Совпадение ID, %", None)
        stats["Реакция модели, мс"] = avg(v for _, v in self.reactions)
        cnt = self.counts
        lat = [x["latency"] for x in f if x["latency"] is not None]
        stats.update({"Precision, %": percentage(cnt["tp"], cnt["det"]), "Recall, %": percentage(cnt["tp"], cnt["visible"]),
                      "Смены ID": cnt["switch"], "Кадр p50, мс": float(np.percentile(lat, 50)), "Кадр p95, мс": float(np.percentile(lat, 95))})
        return dict(uuid=s.record.uuid, scenario=s.name, taskId=s.record.task_id,
                    source_version=s.record.metadata.get("appVersion"), fov_axis="horizontal", aspect_ratio="16:9",
                    config=self.c, protocol=mode, eligible=eligible, reason=reason,
                    coverage=coverage, status=status, windows=windows, transitions=self.transitions, switches=self.switches,
                    human_hits=s.hits, human_kills=s.kills, human_misses=s.misses,
                    resolution=[640, 360], tick_hz=120, vision_hz=60, metrics=rows, stats=stats, shots=self.shots, hits=list(self.hits.items()))
