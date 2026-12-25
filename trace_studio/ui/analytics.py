from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDialog, QWidget, QVBoxLayout, QLabel, QComboBox, QFileDialog, QSplitter, QTextEdit
from .widgets import box, button, table, BLUE, GREEN
from ..render.simulation import assess, axes, ray_angle

LABELS = ["Скорость, °/с", "Ускорение, °/с²", "Ошибка, °", "Поражения / попадания",
          "Между событиями, с", "Удержание за 0,5 с, %", "Кадр, мс"]


def series(sim, frames):
    data = {}
    for human in (True, False):
        name = "Human" if human else "Human-like"
        aims = [sim.aim(k/120) for k in range(7200)] if human else [f["aim"] for f in frames]
        directions = [axes(*a)[2] for a in aims]
        speeds = np.array([0]+[120*ray_angle(a, b) for a, b in zip(directions, directions[1:])])
        if human:
            obs = [assess(sim.balls(i/120), aim) for i, aim in enumerate(aims)]
            errors = [x[0] for x in obs]
            inside = [bool(x[1]) for x in obs]
            events = sim.kills if sim.report.protocol == "WORK" else sim.hits
            counts = np.searchsorted([t for t, _ in events], np.arange(len(aims))/120, side="right")
        else:
            errors = [f["model_error"] for f in frames]
            inside = [f["model_in"] for f in frames]
            counts = np.array([f["hits"] for f in frames])
        indices = np.flatnonzero(np.diff(counts, prepend=0) > 0)
        intervals = np.full(len(aims), np.nan)
        intervals[indices[1:]] = np.diff(indices)/120
        valid = np.array([x is not None for x in errors], float)

        def rolling(v):
            return np.convolve(v, np.ones(60), mode="full")[:len(v)]
        den = rolling(valid)
        stability = np.divide(rolling(inside)*100, den, out=np.full(len(aims), np.nan), where=den > 0)
        values = [speeds, np.diff(speeds, prepend=0)*120, errors, counts, intervals, stability]
        if sim.report.protocol == "TIME":
            values[3] = values[4] = None
        if not human:
            values.append([f["latency"] for f in frames])
        for label, v in zip(LABELS, values):
            if v is not None:
                data[name+" · "+label] = np.array(v, dtype=float)
    return data


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".")
    return str(v)


class Analysis(QWidget):
    directions: dict[str, np.ndarray]
    graph: Any
    jump = Signal(int)

    def __init__(self):
        super().__init__()
        self.report = {}
        self.layout_ = QVBoxLayout(self)
        self.title = QLabel("После расчёта здесь появятся метрики и графики")
        self.title.setWordWrap(True)
        self.layout_.addWidget(self.title)
        self.top = QSplitter()
        self.layout_.addWidget(self.top, 2)
        row, line = box(True)
        self.choice = QComboBox()
        self.choice.currentIndexChanged.connect(self.plot)
        line.addWidget(self.choice)
        self.value = QLabel()
        line.addWidget(self.value, 1)
        self.window_button = button("Окна", self.windows)
        line.addWidget(self.window_button)
        line.addWidget(button("Переходы", self.transitions))
        line.addWidget(button("Распределения", self.histograms))
        line.addWidget(button("Карта", self.heat))
        line.addWidget(button("PNG", self.save))
        self.layout_.addWidget(row)
        self.graph = pg.PlotWidget(background="#101824")
        self.graph.showGrid(x=True, y=True, alpha=.16)
        self.graph.setLabel("bottom", "Время", units="с")
        self.graph.addLegend()
        self.graph.scene().sigMouseMoved.connect(self.hover)
        self.graph.scene().sigMouseClicked.connect(lambda ev: self.jump.emit(self.position(ev.scenePos())))
        self.layout_.addWidget(self.graph, 3)
        self.data = {}
        self.time_cursor = pg.InfiniteLine(angle=90, pen="#aabbcc")

    def position(self, pos):
        return max(0, round(self.graph.getPlotItem().vb.mapSceneToView(pos).x()*120))

    def hover(self, pos):
        k = self.position(pos)
        self.time_cursor.setPos(k/120)
        vals = [fmt(v[k]) for name, v in self.data.items() if name.endswith(
            "· "+self.choice.currentText()) and k < len(v) and np.isfinite(v[k])]
        self.value.setText(f"{k/120:.3f} с    "+"  /  ".join(vals))

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "График", "plot.png", "PNG (*.png)")
        if path:
            self.graph.grab().save(path)

    def set_result(self, r, data):
        while self.top.count():
            widget = self.top.widget(0)
            if widget is None:
                break
            widget.setParent(None)
        self.report = r
        self.window_button.setVisible(bool(r.get("windows")))
        self.title.setText(
            f"{r['protocol']}    {r['status']}    ·    Покрытие {r['coverage']:.2%}    ·    {r['reason']}")
        rows = []
        for k, (a, b) in r["metrics"].items():
            delta = "—"
            if r["eligible"] and None not in (a, b):
                delta = f"{b-a:+.3f}"+(" п.п." if "%" in k else "")
            rows.append([k, fmt(a), fmt(b), delta])
        self.top.addWidget(table(["Метрика", "Human", "Human-like", "Δ"], rows))
        info = QTextEdit()
        info.setReadOnly(True)
        labels = {"acceleration": "Ускорение, ×", "time_saving_percent": "Экономия времени, %",
                  "human_hits": "Поражено игроком", "model_hits": "Поражено моделью", "target": "Объём"}
        info.setPlainText("\n".join(f"{labels.get(k, k)}    {fmt(v)}" for k,
                          v in r["stats"].items() if k != "status"))
        self.top.addWidget(info)
        self.top.setSizes([650, 270])
        self.data = data
        self.choice.clear()
        self.choice.addItems([s for s in LABELS if any(k.endswith("· "+s) for k in data)])

    def windows(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Окна · абсолютное время в секундах · двойной щелчок для перехода")
        dialog.resize(970, 500)
        events = self.report["windows"]
        rows = [[fmt(a[key]) for key in ("id", "start", "end", "observed_until", "human", "model", "state")]
                for a in events]
        grid = table(["ID", "Начало", "Конец", "Наблюдалась до", "Human", "Human-like", "Статус"], rows)
        grid.horizontalHeader().setSectionResizeMode(6, grid.horizontalHeader().ResizeMode.ResizeToContents)
        grid.cellDoubleClicked.connect(lambda i, j: (
            dialog.accept(), self.jump.emit(round(events[i]["start"]*120))))
        QVBoxLayout(dialog).addWidget(grid)
        dialog.exec()

    def transitions(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Захваты Human-like · двойной щелчок для перехода")
        dialog.resize(780, 480)
        events = self.report.get("transitions", [])
        rows = []
        for a in events:
            duration = (a["last_shot"]-a["start"])*1000 if "last_shot" in a else None
            rows.append([fmt(a["start"]), a["track"], fmt(a["reaction_ms"]),
                        a["attempts"], fmt(duration), fmt(a.get("hit"))])
        grid = table(["Время, с", "Трек", "Реакция, мс", "Попытки", "До выстрела, мс", "ID поражения"], rows)
        grid.cellDoubleClicked.connect(lambda i, j: (
            dialog.accept(), self.jump.emit(round(events[i]["start"]*120))))
        QVBoxLayout(dialog).addWidget(grid)
        dialog.exec()

    def histograms(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Распределения")
        dialog.resize(800, 600)
        col = QVBoxLayout(dialog)
        for label, series_ in [
            ("Реакция модели, мс", [(GREEN, [a["reaction_ms"] for a in self.report.get("transitions", [])])]),
                ("Ошибка, °", [(color, self.data[name+" · Ошибка, °"]) for name, color in [("Human", BLUE), ("Human-like", GREEN)]])]:
            chart = pg.PlotWidget(background="#101824")
            chart.setLabel("bottom", label)
            chart.setLabel("left", "Доля, %")
            col.addWidget(chart)
            arrays = [np.array(a)[np.isfinite(a)] for _, a in series_]
            edges = np.histogram_bin_edges(np.concatenate(arrays), bins=40)
            for (color, _), arr in zip(series_, arrays):
                if len(arr):
                    counts, _ = np.histogram(arr, edges)
                    chart.plot(edges, counts*100/len(arr), stepMode="center", pen=pg.mkPen(color, width=2))
        dialog.exec()

    def heat(self):
        dialog = QDialog(self)
        dialog.resize(900, 480)
        dialog.setWindowTitle("Средняя ошибка по направлению камеры · градусы")
        plot: Any = pg.GraphicsLayoutWidget()
        QVBoxLayout(dialog).addWidget(plot)
        maps = []
        for name in ("Human", "Human-like"):
            err = self.data[name+" · Ошибка, °"]
            p, y = self.directions[name]
            sel = np.isfinite(err)
            bins = [np.linspace(-180, 180, 181), np.linspace(-90, 90, 91)]
            counts, *_ = np.histogram2d(y[sel], -p[sel], bins=bins)
            sums, *_ = np.histogram2d(y[sel], -p[sel], bins=bins, weights=err[sel])
            maps.append(np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0))
        maximum = max(.001, max(float(np.nan_to_num(a).max()) for a in maps))
        from PySide6.QtCore import QRectF
        for name, arr in zip(("Human", "Human-like"), maps):
            panel = plot.addPlot(title=name)
            panel.setLabel("bottom", "Азимут, °")
            panel.setLabel("left", "Высота, °")
            image = pg.ImageItem(arr, axisOrder="col-major")
            panel.addItem(image)
            image.setRect(QRectF(-180, -90, 360, 180))
            panel.addColorBar(image, values=(0, maximum), colorMap="viridis", interactive=False)
            x, y = np.where(np.isfinite(arr))
            if len(x):
                panel.setRange(xRange=(x.min()*2-182, x.max()*2-176), yRange=(y.min()*2-92, y.max()*2-86))
        dialog.exec()

    def plot(self, *_):
        self.graph.clear()
        for name, v in self.data.items():
            if name.endswith("· "+self.choice.currentText()):
                i = np.flatnonzero(np.isfinite(v))
                self.graph.plot(i/120, v[i], pen=pg.mkPen(BLUE if name.startswith("Human ·")
                                else GREEN, width=1.5), name=name.split(" ·")[0])
        self.graph.addItem(self.time_cursor)
        self.graph.enableAutoRange()
