import sys
import json
from pathlib import Path
from time import perf_counter
from bisect import bisect_left, bisect_right
from collections import deque
import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QStandardPaths, QSettings, QAbstractTableModel, QModelIndex, QPersistentModelIndex
from PySide6.QtGui import QShortcut, QKeySequence, QColor
from PySide6.QtWidgets import (QApplication, QMainWindow, QLabel, QLineEdit, QComboBox,
                               QSplitter, QTabWidget, QTreeWidget, QTreeWidgetItem, QFileDialog, QProgressBar, QCheckBox,
                               QDoubleSpinBox, QListWidget, QAbstractItemView, QTableView, QTextEdit,
                               QDialog, QVBoxLayout, QInputDialog, QMenu)
from .. import __version__
from ..domain.config import DEFAULTS
from ..io.storage import Store, export
from ..io.dataset import load_dataset
from ..render.simulation import ReplaySimulation
from ..render.scene import Viewport, debug_frames
from ..evaluation.experiment import Experiment
from .widgets import SpeedTrace, box, button, table, Settings, Debug, Timeline, STYLE, BLUE, GREEN
from .analytics import Analysis, series, fmt


class Job(QThread):
    progress = Signal(int, str)
    partial = Signal(object)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.error = None
        self.value = None

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError()

    def run(self):
        try:
            self.value = self.fn(self)
        except InterruptedError:
            pass
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.error = str(exc) or type(exc).__name__


class Telemetry(QAbstractTableModel):
    def __init__(self, sim, events=False):
        super().__init__()
        self.sim = sim
        self.events = events
        self.head = ["Время, с", "Код", "A", "B", "Ветвь"] if events else [
            "Время, с", "Pitch", "Yaw", "Позиция XYZ"]

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()):
        return len(self.sim.data.events if self.events else self.sim.data.camera_angles[0])

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()):
        return len(self.head)

    def headerData(self, i, orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            return self.head[i] if orientation == Qt.Orientation.Horizontal else str(i+1)

    def data(self, index, role: int = Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and index.isValid():
            from ..render.simulation import interpolate
            i = index.row()
            if self.events:
                row = self.sim.data.events[i]
            else:
                t = self.sim.data.camera_angles[0][i]
                row = (t, *self.sim.aim(t), ", ".join(map(fmt, interpolate(self.sim.data.camera_position, t))))
            return fmt(row[index.column()])


class MainWindow(QMainWindow):
    def __init__(self, root=None):
        super().__init__()
        self.setWindowTitle("TRACE   /   Лаборатория визуального наведения")
        self.resize(1460, 860)
        self.store = Store(root or Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)))
        self.pref = QSettings(str(self.store.root/"settings.ini"), QSettings.Format.IniFormat)
        self.job = None
        self.calculating = False
        self.busy = False
        self.sim = None
        self.catalog = {}
        self.playing = False
        self.frames = []
        self.result = None
        self.tick = 0
        self.aligned = None
        self.presentation = None
        self.full = None
        self.last_debug = -1
        self.runs = []
        self.previous = 0.0
        self.config = DEFAULTS | json.loads(str(self.pref.value("config", "{}")))
        # 1.0 saved its disabled default even if the user never touched the switch.
        if not self.pref.contains("flow_default_v2"):
            self.config["flow"] = True
        self.clock = QTimer(self)
        self.clock.setTimerType(Qt.TimerType.PreciseTimer)
        self.clock.setInterval(16)
        self.clock.timeout.connect(self.advance)
        self.refreshes = deque(maxlen=90)
        self.swaps = deque(maxlen=90)
        outer, layout = box()
        layout.setContentsMargins(10, 6, 10, 5)
        self.setCentralWidget(outer)
        top, bar = box(True)
        brand = QLabel("TRACE")
        brand.setProperty("brand", True)
        bar.addWidget(brand)
        self.importer = button("Импорт  ▾", lambda: None)
        menu = QMenu(self)
        for i, s in enumerate(["Архив ZIP / 7Z", "Папка", "Пара AVRO + JSON"]):
            menu.addAction(s, lambda checked=False, i=i: self.import_files(i))
        self.importer.setMenu(menu)
        bar.addWidget(self.importer)
        self.left_button = button("Библиотека", lambda: self.toggle(
            self.left), "Показать или скрыть библиотеку")
        bar.addWidget(self.left_button)
        self.heading = QLabel("Импортируйте локальные реплеи и выберите плейлист")
        bar.addWidget(self.heading, 1)
        self.stats = QLabel()
        self.stats.setProperty("muted", True)
        bar.addWidget(self.stats)
        bar.addWidget(button("Параметры", lambda: self.toggle(self.settings)))
        bar.addWidget(button("⛶", self.fullscreen, "Полноэкранный режим · F11"))
        layout.addWidget(top)
        self.split = QSplitter()
        self.split.setChildrenCollapsible(False)
        layout.addWidget(self.split, 1)
        self.left, col = box()
        self.left.setMinimumWidth(175)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск сценария")
        self.search.textChanged.connect(self.filter)
        col.addWidget(self.search)
        self.filterbox = QComboBox()
        self.filterbox.addItems(["Все сценарии", "WORK", "TIME", "WINDOWS",
                                "Полное сравнение", "С ограничениями", "Только просмотр", "Ошибка"])
        self.filterbox.currentIndexChanged.connect(self.filter)
        col.addWidget(self.filterbox)
        self.library = QTreeWidget()
        self.library.setHeaderHidden(True)
        self.library.setIndentation(12)
        self.library.currentItemChanged.connect(self.select)
        col.addWidget(self.library)
        self.count = QLabel()
        col.addWidget(self.count)
        self.split.addWidget(self.left)
        center, main_layout = box()
        self.split.addWidget(center)
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        self.reason.setProperty("muted", True)
        main_layout.addWidget(self.reason)
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, 1)
        self.scene, sc = box()
        self.tabs.addTab(self.scene, "Прохождение")
        self.panels = []
        self.views = []
        self.labels = []
        self.details = []
        self.traces = []
        self.trace_tick = -100
        sides, sl = box(True)
        sc.addWidget(sides, 1)
        for i, (name, color) in enumerate([("HUMAN", BLUE), ("HUMAN-LIKE", GREEN)]):
            panel, pl = box()
            line, ll = box(True)
            title = QLabel(name)
            title.setStyleSheet(f"font-weight:bold;color:{color};letter-spacing:1px")
            ll.addWidget(title)
            label = QLabel()
            label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            ll.addWidget(label, 1)
            ll.addWidget(button("⛶", lambda i=i: self.expand(i), "Развернуть или вернуть панель"))
            view = Viewport(color)
            if not i and hasattr(view, "frameSwapped"):
                view.frameSwapped.connect(lambda: self.swaps.append(perf_counter()))
            view.expand.connect(lambda i=i: self.expand(i))
            pl.addWidget(line)
            pl.addWidget(view, 1)
            info = QLabel()
            info.setProperty("muted", True)
            pl.addWidget(info)
            trace = SpeedTrace(color)
            self.traces.append(trace)
            pl.addWidget(trace)
            self.labels.append(label)
            self.details.append(info)
            self.views.append(view)
            self.panels.append(panel)
            sl.addWidget(panel, 1)
        strip, st = box(True)
        self.layer_checks = {}
        self.hidden = False
        for name in ("След", "План", "Цель", "Прогноз", "Ошибка", "Треки", "События"):
            cb = QCheckBox(name)
            cb.setChecked(name not in ("Ошибка", "Треки"))
            cb.toggled.connect(self.draw)
            self.layer_checks[name] = cb
            st.addWidget(cb)
        self.length = QDoubleSpinBox()
        self.length.setRange(.1, 5)
        self.length.setSingleStep(.1)
        self.length.setValue(.6)
        self.length.setSuffix(" с")
        self.length.setToolTip("Длина затухающего следа")
        self.length.valueChanged.connect(self.draw)
        st.addWidget(self.length)
        self.hide_button = button("Скрыть", self.hide_layers, "Все слои · H")
        st.addWidget(self.hide_button)
        sc.addWidget(strip)
        self.debug = Debug()
        self.tabs.addTab(self.debug, "OpenCV")
        self.analysis = Analysis()
        self.analysis.jump.connect(self.jump)
        self.tabs.addTab(self.analysis, "Результаты")
        self.telemetry = QTableView()
        telemetry, tl = box()
        self.tele_type = QComboBox()
        self.tele_type.addItems(["Камера", "События"])
        self.tele_type.currentIndexChanged.connect(self.tele)
        tl.addWidget(self.tele_type)
        tl.addWidget(self.telemetry)
        self.telemetry.doubleClicked.connect(lambda index: self.jump(
            round(float(index.siblingAtColumn(0).data())*120)))
        self.tabs.addTab(telemetry, "Телеметрия")
        history, hl = box()
        self.history = QListWidget()
        self.history.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.history.itemDoubleClicked.connect(lambda *_: self.open_run())
        hl.addWidget(self.history)
        row, r = box(True)
        for s, fn in [("Открыть", self.open_run), ("Сравнить выбранные", self.compare), ("Загрузить JSON", self.load_json), ("Экспорт CSV + JSON", self.export_run)]:
            r.addWidget(button(s, fn))
        hl.addWidget(row)
        self.tabs.addTab(history, "История")
        self.profile = QTextEdit()
        self.profile.setReadOnly(True)
        self.tabs.addTab(self.profile, "Профиль")
        self.events_menu = QMenu(self)
        self.events_menu.addAction("К поражению №…", self.align)
        self.events_menu.addAction("Показ для защиты · F10", self.present)
        actions = button("Вид", lambda: None)
        actions.setMenu(self.events_menu)
        bar.addWidget(actions)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.seek)
        main_layout.addWidget(self.timeline)
        controls, cl = box(True)
        self.start = button("Старт", self.play, "Пауза или продолжение · Space")
        self.start.setProperty("primary", True)
        self.fast = button("Рассчитать", lambda: self.calculate(False), "Новый расчёт без ожидания показа")
        self.repeat = button("Повтор", lambda: self.calculate(True), "Новый запуск с настройками справа")
        for b in (button("↺", lambda: self.seek(0), "Вернуться к началу · R"), self.start,
                  button("◀", lambda: self.nudge(-1), "Назад на 1/120 с"), button("▶",
                                                                                  lambda: self.nudge(1), "Вперёд на 1/120 с"),
                  button("‹●", lambda: self.hit(-1), "Предыдущее попадание"), button("●›", lambda: self.hit(1), "Следующее попадание")):
            cl.addWidget(b)
        self.speed = QComboBox()
        self.speed.addItems(["0.1×", "0.25×", "0.5×", "1×"])
        self.speed.setCurrentIndex(3)
        cl.addWidget(self.speed)
        self.at = QDoubleSpinBox()
        self.at.setDecimals(3)
        self.at.setSuffix(" с")
        self.at.setRange(0, 300)
        self.at.editingFinished.connect(lambda: self.seek(round(self.at.value()*120)))
        cl.addWidget(self.at)
        cl.addStretch()
        cl.addWidget(self.fast)
        cl.addWidget(self.repeat)
        main_layout.addWidget(controls)
        self.settings = Settings(self.store)
        self.settings.load(self.config)
        self.settings.applied.connect(self.apply)
        self.split.addWidget(self.settings)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([220, 920, 320])
        footer, fl = box(True)
        layout.addWidget(footer)
        self.status = QLabel("Готово")
        fl.addWidget(self.status, 1)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(170)
        fl.addWidget(self.progress)
        self.cancel = button("Отмена", self.stop_job)
        fl.addWidget(self.cancel)
        fl.addWidget(button("Экспорт", self.export_run))
        self.tabs.currentChanged.connect(self.draw)
        self.set_busy(False)
        for key, fn in {"Space": self.play, "R": lambda: self.seek(0), "Left": lambda: self.nudge(-1), "Right": lambda: self.nudge(1),
                        "Shift+Left": lambda: self.nudge(-120), "Shift+Right": lambda: self.nudge(120), "F10": self.present, "F11": self.fullscreen, "H": self.hide_layers,
                        "Esc": self.restore}.items():
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(fn)
        if self.pref.contains("geometry"):
            self.restoreGeometry(self.pref.value("geometry"))
            self.split.restoreState(self.pref.value("split"))
            self.left.setVisible(bool(self.pref.value("left", True, type=bool)))
            self.settings.setVisible(bool(self.pref.value("right", True, type=bool)))
        elif QApplication.primaryScreen().availableGeometry().width() <= 1400:
            self.settings.hide()
            self.resize(1260, 680)
        self.restore_library()

    def toggle(self, w):
        w.setVisible(w.isHidden())

    def fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def expand(self, i):
        self.full = i if self.full != i else None
        for n, w in enumerate(self.panels):
            w.setVisible(self.full in (None, n))

    def present(self):
        self.tabs.setCurrentIndex(0)
        if self.presentation is None:
            self.presentation = (not self.left.isHidden(), not self.settings.isHidden(), self.isFullScreen())
            self.left.hide()
            self.settings.hide()
            self.showFullScreen()
        else:
            left, right, full = self.presentation
            self.presentation = None
            self.left.setVisible(left)
            self.settings.setVisible(right)
            if not full:
                self.showNormal()

    def align(self):
        if not self.result or self.result["protocol"] != "WORK" or not self.result["hits"]:
            self.status.setText("Сравнение по номеру поражения доступно после WORK")
            return
        k, ok = QInputDialog.getInt(self, "Сравнить прогресс", "Номер поражения",
                                    1, 1, len(self.result["hits"]))
        if ok:
            from math import ceil
            assert self.sim is not None
            self.jump(ceil(self.sim.kills[k-1][0]*120))
            self.aligned = round(self.result["hits"][k-1][1]*120)
            self.status.setText(f"Поражение №{k} · продолжение вернёт общую шкалу")
            self.draw()

    def restore(self):
        if self.presentation is not None:
            self.present()
        elif self.full is not None:
            self.expand(self.full)
        elif self.isFullScreen():
            self.showNormal()

    def hide_layers(self):
        self.hidden = not self.hidden
        self.trace_tick = -100
        self.hide_button.setText("Показать" if self.hidden else "Скрыть")
        self.draw()

    def set_busy(self, flag):
        self.busy = flag
        for w in (self.progress, self.cancel):
            w.setVisible(flag)
        for w in (self.importer, self.library, self.fast, self.repeat):
            w.setEnabled(not flag)
        self.fast.setEnabled(not flag and bool(self.sim and self.sim.runnable))
        self.repeat.setEnabled(self.fast.isEnabled())
        self.start.setEnabled(bool(self.sim) and (not flag or getattr(self, "calculating", False)))

    def submit(self, fn, done, partial=None):
        if self.busy:
            return
        self.calculating = partial is not None
        self.set_busy(True)
        self.progress.setValue(0)
        self.job = Job(fn)
        self.job.progress.connect(self.report_progress)
        if partial:
            self.job.partial.connect(partial)
        self.done_callback = done
        self.job.finished.connect(self.finished)
        self.job.start()

    def report_progress(self, value, label):
        self.progress.setValue(value)
        self.status.setText(label)

    def stop_job(self):
        if self.job:
            self.job.requestInterruption()
            self.pause()

    def finished(self):
        job = self.job
        if job is None:
            return
        self.job = None
        calc = self.calculating
        self.calculating = False
        self.set_busy(False)
        if job.error or job.value is None:
            self.status.setText(("Ошибка · "+job.error) if job.error else "Отменено")
            if calc:
                self.reset_run()
        else:
            self.done_callback(job.value)
        job.deleteLater()

    def import_files(self, mode):
        if mode == 1:
            source = QFileDialog.getExistingDirectory(self, "Папка реплеев")
        else:
            source, _ = QFileDialog.getOpenFileName(
                self, "Реплеи", "", "Архив (*.zip *.7z *.7zp)" if not mode else "Реплей (*.avro *.json)")
        if not source:
            return
        playlist, _ = QFileDialog.getOpenFileName(self, "Плейлист", "", "JSON (*.json)")
        if playlist:
            self.pause()
            self.restore_library((source, playlist))

    def restore_library(self, source=None):
        def worker(job):
            warnings = []
            if source:
                job.progress.emit(0, "Чтение архива и плейлиста…")
                manifest = load_dataset(*source, cancel=job.check)
                job.check()
                self.store.add(manifest.records)
                warnings = manifest.warnings
            catalog = {}
            records = list(self.store.records())
            for i, rec in enumerate(records):
                job.check()
                job.progress.emit(round(100*i/len(records)), "Проверка данных · "+str(rec.task_name))
                try:
                    catalog[rec.uuid] = (ReplaySimulation.load(rec), None, rec)
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    catalog[rec.uuid] = (None, str(exc), rec)
            return catalog, warnings
        self.submit(worker, self.populate)

    def populate(self, value):
        self.catalog, warnings = value
        self.library.blockSignals(True)
        self.library.clear()
        groups = {}
        self.items = {}
        for uuid, (s, error, r) in self.catalog.items():
            name = (s.name if s else None) or r.task_name or r.task_id
            if r.task_id not in groups:
                groups[r.task_id] = QTreeWidgetItem(self.library, [name])
            parent = groups[r.task_id]
            level = 3 if not s else 0 if s.report.eligible else 1 if s.runnable else 2
            code = s.report.protocol if s else "Ошибка"
            desc = error if not s else s.report.reason
            item = QTreeWidgetItem(parent, [f"● {code}   {fmt(r.metadata.get('score'))}   ·   {uuid[:5]}"])
            item.setData(0, Qt.ItemDataRole.UserRole, uuid)
            item.setData(0, Qt.ItemDataRole.UserRole+1, level)
            item.setToolTip(0, f"{uuid}\n{desc}")
            item.setForeground(0, QColor([GREEN, "#ffd166", BLUE, "#ff647c"][level]))
            self.items[uuid] = item
        self.library.expandAll()
        self.library.blockSignals(False)
        self.filter()
        if self.items:
            key = self.pref.value("last", "")
            self.library.setCurrentItem(self.items.get(key, next(iter(self.items.values()))))
        if warnings or not getattr(self, "runs", []):
            self.status.setText(" · ".join(warnings[:2]) or "Библиотека готова")
        self.status.setToolTip("\n".join(warnings))

    def filter(self, *_):
        if not hasattr(self, "items"):
            return
        n = 0
        for uuid, item in self.items.items():
            s, _, r = self.catalog[uuid]
            idx = self.filterbox.currentIndex()
            show = self.search.text().lower() in (r.task_name+uuid+item.parent().text(0)).lower() and (
                not idx or (idx <= 3 and s and s.report.protocol == self.filterbox.currentText()) or idx == 4+item.data(0, Qt.ItemDataRole.UserRole+1))
            item.setHidden(not show)
            n += int(bool(show))
        for i in range(self.library.topLevelItemCount()):
            group = self.library.topLevelItem(i)
            if group is not None:
                children = (group.child(j) for j in range(group.childCount()))
                group.setHidden(all(child is None or child.isHidden() for child in children))
        self.count.setText(f"Записи    {n} / {len(self.catalog)}")

    def select(self, item, *_):
        if not item or self.busy:
            return
        if not item.parent():
            item = next((item.child(j) for j in range(item.childCount()) if not item.child(j).isHidden()), None)
            if not item:
                return
        key = item.data(0, Qt.ItemDataRole.UserRole)
        self.pref.setValue("last", key)
        self.pause()
        self.config = self.settings.values()
        self.sim, error, r = self.catalog[key]
        s = self.sim
        self.heading.setText((s.name if s and s.name else r.task_name) +
                             ("    /    "+s.report.protocol if s else ""))
        self.reason.setText(error if not s else (
            "Сравнение   ·   " if s.report.eligible else "Ограничение   ·   ")+s.report.reason)
        self.set_busy(False)
        self.timeline.events[0] = sorted([(t, True) for t, _ in s.hits]+[(t, False)
                                         for t in s.misses]) if s else []
        self.reset_run()
        self.tele()
        self.refresh_history()
        self.player_profile()
        if s and self.runs:
            self.history.setCurrentRow(0)
            latest = self.runs[0][2]
            if latest.get("versions", {}).get("trace") == __version__ and latest["config"] == self.config:
                self.open_run(False)
            else:
                self.status.setText("Старт выполнит новый расчёт · предыдущие результаты доступны в истории")

    def player_profile(self):
        self.profile.clear()
        if not self.sim:
            return
        from ..render.simulation import ray_angle, axes
        others = [a for a, _, _ in self.catalog.values() if a and a is not self.sim and a.record.task_id ==
                  self.sim.record.task_id]
        rows = ["По другим UUID того же сценария" if others else "Описательный профиль · единственный UUID, без калибровки"]
        for s in others or [self.sim]:
            ts, angles = s.data.camera_angles
            rays = [axes(*a[:2])[2] for a in angles]
            speed = [ray_angle(a, b)/(v-u) for u, v, a, b in zip(ts, ts[1:], rays, rays[1:]) if v > u]
            if speed:
                rows.append(
                    f"\n{s.record.uuid}\nУгловая скорость p50 / p95    {np.median(speed):.2f} / {np.percentile(speed, 95):.2f} °/с")
            kills = [t for t, _ in s.kills]
            if len(kills) > 1:
                rows.append(f"Медиана интервала поражений    {np.median(np.diff(kills))*1000:.1f} мс")
            if len(kills) > 1 and speed:
                delays = []
                moving = []
                for prev, finish in zip(kills, kills[1:]):
                    j = bisect_left(ts, prev)
                    stop = bisect_left(ts, finish)
                    if len(speed) != len(ts)-1:
                        continue
                    first = next((k for k in range(j, stop-1) if min(speed[k:k+2]) > 10), None)
                    if first is not None:
                        delays.append(ts[first]-prev)
                        moving.append(finish-ts[first])
                if delays:
                    rows.append(
                        f"Ожидание до движения >10°/с два отсчёта подряд    {np.median(delays)*1000:.1f} мс")
                    rows.append(f"От начала движения до поражения    {np.median(moving)*1000:.1f} мс")
            waits = [min(t for t, _ in s.hits if t > m)-m for m in s.misses if s.hits and m < s.hits[-1][0]]
            if waits:
                rows.append(f"От промаха до следующего попадания    {np.median(waits)*1000:.1f} мс")
        self.profile.setPlainText("\n".join(rows))

    def tele(self, *_):
        self.model = Telemetry(self.sim, self.tele_type.currentIndex() == 1) if self.sim else None
        self.telemetry.setModel(self.model)
        self.telemetry.horizontalHeader().setStretchLastSection(True)

    def reset_run(self):
        self.pause()
        self.frames = []
        self.result = None
        self.fast_mode = False
        self.from_history = False
        self.data = {}
        self.tick = 0
        self.last_debug = -1
        self.aligned = None
        self.trace_tick = -100
        self.timeline.limit = round(self.sim.duration*120) if self.sim else 7200
        self.at.setMaximum(self.timeline.limit/120)
        self.timeline.events[1] = []
        self.tabs.setCurrentIndex(0)
        self.tabs.setTabEnabled(2, False)
        self.tabs.setTabEnabled(1, False)
        self.stats.clear()
        if self.sim:
            self.reason.setText(
                ("Сравнение    ·    " if self.sim.report.eligible else "Ограничение    ·    ")+self.sim.report.reason)
        self.draw()

    def apply(self, c):
        if self.busy:
            self.status.setText("Дождитесь окончания расчёта или отмените его")
            return
        self.config = c
        self.reset_run()
        self.status.setText("Параметры применены · нажмите Старт")

    def calculate(self, play):
        if self.busy or not self.sim or not self.sim.runnable:
            return
        self.config = self.settings.values()
        self.reset_run()
        self.fast_mode = not play
        sim = self.sim
        c = self.config.copy()

        def worker(job):
            run = Experiment(sim, c)
            last = 0
            while not run.done:
                job.check()
                # Bound look-ahead during live viewing. Paused and fast runs can finish freely.
                while play and self.playing and len(run.frames) > self.tick + 60:
                    job.check()
                    job.msleep(4)
                run.tick()
                k = len(run.frames)
                if k % 12 == 0 or run.done:
                    job.partial.emit((run.frames[last:k], list(run.shots)))
                    last = k
                    job.progress.emit(min(98, int(100*k/run.limit)),
                                      f"Расчёт   {k/120:.2f} с    ·    seed {c['seed']}")
            result = run.result()
            job.progress.emit(99, "Сохранение расчёта…")
            data = series(sim, run.frames)
            job.check()
            self.store.save(result, run.frames)
            return result, data
        self.submit(worker, self.complete, self.partial)
        if play:
            self.resume()

    def partial(self, payload):
        chunk, shots = payload
        self.frames.extend(chunk)
        if len(self.timeline.events[1]) != len(shots):
            self.timeline.events[1] = shots
        self.timeline.limit = max(7200, len(self.frames))
        self.at.setMaximum(self.timeline.limit/120)
        self.tabs.setTabEnabled(1, True)
        if len(self.frames) == len(chunk):
            self.draw()

    def complete(self, payload):
        self.result, self.data = payload
        self.at.setMaximum(self.timeline.limit/120)
        assert self.sim is not None
        self.analysis.directions = {"Human": np.array([self.sim.aim(i/120) for i in range(7200)]).T,
                                    "Human-like": np.array([f["aim"] for f in self.frames]).T}
        self.analysis.set_result(self.result, self.data)
        self.tabs.setTabEnabled(2, True)
        self.reason.setText(f"{self.result['status']}    ·    {self.result['reason']}")
        self.refresh_history()
        self.status.setText(f"Сохранено   ·   {self.result['status']}   ·   {self.result['reason']}")
        if self.fast_mode and not self.playing and self.tick == 0:
            self.tabs.setCurrentIndex(2)
        self.draw()

    def refresh_history(self):
        self.history.clear()
        self.runs = self.store.history(self.sim.record.uuid) if self.sim else []
        for i, t, r in self.runs:
            c = r["config"]
            self.history.addItem(
                f"#{i}    {t.replace('T', ' ')}    ·    {r['status']}    ·    {c['strategy']}    ·    seed {c['seed']}    ·    LK {'вкл' if c['flow'] else 'выкл'}    ·    v{r.get('versions', {}).get('trace', '—')}")

    def open_run(self, report=True):
        index = self.history.currentRow()
        if self.busy or index < 0:
            return
        i, _, r = self.runs[index]
        sim = self.sim
        self.reset_run()

        def worker(_job):
            frames = self.store.frames(i)
            return frames, series(sim, frames)

        def loaded(payload):
            self.frames, data = payload
            self.from_history = True
            self.config = r["config"]
            self.timeline.events[1] = list(map(tuple, r["shots"]))
            self.timeline.limit = max(7200, len(self.frames))
            self.tabs.setTabEnabled(1, True)
            self.complete((r, data))
            self.status.setText(f"Просмотр #{i} · TRACE {r.get('versions', {}).get('trace', '—')} · поток " +
                                ("включён" if self.config["flow"] else "выключен") +
                                " · Повтор использует параметры справа")
            self.tabs.setCurrentIndex(2 if report else 0)
            self.draw()
        self.submit(worker, loaded)

    def compare(self):
        runs = [self.runs[self.history.row(item)] for item in self.history.selectedItems()]
        if len(runs) < 2:
            self.status.setText("Выберите несколько запусков через Ctrl или Shift")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Сравнение запусков · Human-like")
        dialog.resize(780, 480)
        layout = QVBoxLayout(dialog)
        rows = [["Статус", *[r["status"] for _, _, r in runs]]]
        for k in DEFAULTS:
            vals = [r["config"].get(k) for _, _, r in runs]
            if len(set(vals)) > 1:
                rows.append([k, *vals])
        for k in runs[0][2]["metrics"]:
            rows.append([k, *[fmt(r["metrics"].get(k, [None, None])[1]) for _, _, r in runs]])
        layout.addWidget(table(["Параметр", *[f"#{i}" for i, _, _ in runs]], rows))
        dialog.exec()

    def load_json(self):
        path, _ = QFileDialog.getOpenFileName(self, "Конфигурация", "", "JSON (*.json)")
        if not path or self.busy:
            return
        try:
            r = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            if not self.sim or r.get("uuid") != self.sim.record.uuid:
                raise ValueError("Сначала выберите исходную запись UUID из JSON")
            c = r["config"]
            if set(c) != set(DEFAULTS) or not QColor(c["color"]).isValid() or len(c["color"]) != 7:
                raise ValueError("Несовместимый профиль")
            self.settings.load(c)
            if self.settings.values() != c:
                raise ValueError("Недопустимые параметры")
            self.apply(self.settings.values())
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.settings.load(self.config)
            self.status.setText(str(exc))

    def export_run(self):
        if self.sim is None or not self.result or self.busy:
            self.status.setText("Для экспорта откройте завершённый эксперимент")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Отчёт, конфигурация и такты", f"TRACE-{self.sim.name}.json", "JSON (*.json)")
        if path:
            def worker(_job):
                export(path, self.result, self.frames, self.data)
                return path
            self.pause()
            self.submit(worker, lambda p: self.status.setText("Экспорт CSV и JSON · "+p))

    def play(self):
        if not self.sim or self.busy and not self.calculating:
            return
        if self.playing:
            self.pause()
        elif self.sim.runnable and not self.busy and (not self.frames or
                                                      (self.tick == 0 and not self.from_history and self.config != self.settings.values())):
            self.calculate(True)
        else:
            if self.tick >= self.timeline.limit:
                self.tick = 0
            self.resume()

    def resume(self):
        self.aligned = None
        self.start.setText("Пауза")
        self.playing = True
        self.previous = perf_counter()
        self.fraction = 0.
        self.refreshes.clear()
        self.swaps.clear()
        self.clock.start()

    def pause(self):
        self.clock.stop()
        self.playing = False
        self.start.setText("Старт")

    def advance(self):
        now = perf_counter()
        self.fraction += min(.1, now-self.previous)*120*float(self.speed.currentText()[:-1])
        self.previous = now
        step = int(self.fraction)
        self.fraction -= step
        if not step:
            return
        maximum = max(0, len(self.frames)-1) if self.calculating else self.timeline.limit
        self.tick = min(maximum, self.tick+step)
        self.draw()
        self.refreshes.append(now)
        if len(self.refreshes) > 2 and self.tick % 12 < step:
            fps = (len(self.refreshes)-1)/(now-self.refreshes[0])
            label = f"{fps:.1f} обновл./с"
            if len(self.swaps) > 2 and now-self.swaps[-1] < .2:
                fps = (len(self.swaps)-1)/(self.swaps[-1]-self.swaps[0])
                label = f"{fps:.1f} FPS"
            self.stats.setText(f"{label}   ·   {self.config['fov']:g}°   ·   640×360")
        if not self.calculating and self.tick >= self.timeline.limit:
            self.pause()
            if self.result:
                self.tabs.setCurrentIndex(2)

    def seek(self, k):
        self.aligned = None
        self.pause()
        max_tick = max(0, len(self.frames)-1) if getattr(self, "calculating", False) else self.timeline.limit
        self.tick = max(0, min(max_tick, k))
        self.draw()

    def jump(self, k):
        self.tabs.setCurrentIndex(0)
        self.seek(k)

    def nudge(self, delta):
        self.seek(self.tick+delta)

    def hit(self, direction):
        if not self.sim:
            return
        from math import ceil
        events = self.timeline.events[1] if self.full == 1 else self.timeline.events[0]
        ticks = sorted({ceil(t*120-1e-8) for t, ok in events if ok})
        i = bisect_right(ticks, self.tick) if direction > 0 else bisect_left(ticks, self.tick)-1
        if 0 <= i < len(ticks):
            self.seek(ticks[i])

    def model_balls(self, k):
        s = self.sim
        assert s is not None
        pool = self.frames[k]["pool"]
        if s.report.protocol == "WORK":
            return s.balls(k/120, pool)
        return [b for b in s.balls(k/120) if b[0] in pool]

    def draw(self, *_):
        if not self.sim:
            for v in self.views:
                v.set_data()
            return
        self.timeline.tick = self.tick
        self.timeline.update()
        if not self.at.hasFocus():
            self.at.setValue(self.tick/120)
        s = self.sim
        h = min(round(s.duration*120), self.tick)
        k = min(len(self.frames)-1, self.tick if self.aligned is None else self.aligned)
        snap = self.frames[k] if self.frames else None
        c = self.config
        if self.tabs.currentIndex() == 1 and snap:
            j = k-k % 2
            if j != self.last_debug:
                self.last_debug = j
                images = debug_frames(self.model_balls(j), self.frames[j], c, j)
                for widget, image in zip(self.debug.images, images):
                    widget.show_image(image)
                flows = sum(tr.get("flow") is not None for tr in self.frames[j]["tracks"])
                if not c["flow"]:
                    message = "выключен при расчёте"
                elif j == 0:
                    message = "первый кадр"
                elif not self.frames[j]["tracks"]:
                    message = "поиск контуров"
                elif not flows:
                    message = "нет проверенных пар"
                else:
                    message = f"векторов {flows} · ×8"
                self.debug.flow_title.setText("05   Поток LK · " + message)
                timing = self.frames[j].get("timings", {})
                text = "    ".join(f"{label} {timing[key]:.2f}" for key, label in (("render", "RGB"), ("vision", "Зрение"), (
                    "detection", "Маска и детекция"), ("flow", "Поток"), ("tracking", "Трекинг")) if key in timing)
                self.debug.footer.setText(
                    f"Такт {j}    ·    {j/120:.3f} с    ·    Треков {len(self.frames[j]['tracks'])}    ·    Всего {self.frames[j]['latency']:.2f} мс\n{text} мс")
            return
        if self.tabs.currentIndex() != 0:
            return
        layers = set() if self.hidden else {k for k, w in self.layer_checks.items() if w.isChecked()}
        length = round(self.length.value()*120)

        def mark(side, t):
            events = self.timeline.events[side]
            i = bisect_right(events, (t, True))-1
            if i >= 0 and t-events[i][0] < .12:
                return events[i][1]
        if abs(self.trace_tick-self.tick) >= 12 or not self.playing:
            from ..render.simulation import axes, ray_angle
            self.trace_tick = self.tick
            for trace, angles in zip(self.traces, ([s.aim(j/120) for j in range(max(0, h-240), h+1)],
                                                   [f["aim"] for f in self.frames[max(0, k-240):k+1]])):
                rays = [axes(*a)[2] for a in angles]
                trace.values = [120*ray_angle(a, b) for a, b in zip(rays, rays[1:])]
                trace.setVisible(not self.hidden and self.scene.height() > 330)
                trace.update()
        ht = h/120
        self.labels[0].setText(f"{ht:06.3f} с"+("   ✓" if h == round(s.duration*120) else ""))
        h_count = bisect_right(s.hits, (ht, float('inf')))
        if s.report.protocol == "WORK" and s.kills:
            h_count = f"{h_count}/{len(s.kills)}"
        self.details[0].setText(
            f"Попадания  {h_count}    ·    Счёт игрока  {fmt(s.record.metadata.get('score'))}")
        self.views[0].set_data(s.balls(ht), s.aim(ht), c, None, [s.aim(i/120)
                               for i in range(max(0, h-length), h+1)], layers, mark(0, ht))
        if snap:
            self.labels[1].setText(
                f"{k/120:06.3f} с"+("   ✓" if self.result and k == len(self.frames)-1 else ""))
            count = f"Попадания  {snap['hits']}" if s.report.protocol != "TIME" else (
                "На цели" if snap["model_in"] else "Вне цели")
            if s.report.protocol == "WORK":
                count += f"/{len(s.kills)}"
            if s.report.protocol == "TIME":
                count = snap.get("state", count) + (" · на цели" if snap["model_in"] else "")
            self.details[1].setText(
                f"{count}  ·  ID {snap['target'] or '—'}  ·  {fmt(snap['model_error'])}°  ·  LK {'вкл' if c['flow'] else 'выкл'}")
            self.views[1].set_data(self.model_balls(k), snap["aim"], c, snap, [f["aim"]
                                   for f in self.frames[max(0, k-length):k+1]], layers, mark(1, k/120))
        else:
            self.labels[1].setText("Ожидание" if s.runnable else "Только Human")
            self.details[1].setText("Нажмите Старт для расчёта" if s.runnable else "Сравнение недоступно")
            if s.runnable:
                self.views[1].set_data(s.balls(0), (0, 0), c, None, [], layers, None)
            else:
                self.views[1].set_data()

    def closeEvent(self, event):
        self.pause()
        if self.job:
            self.job.requestInterruption()
            self.job.wait()
        self.pref.setValue("config", json.dumps(self.settings.values()))
        self.pref.setValue("flow_default_v2", True)
        self.pref.setValue("geometry", self.saveGeometry())
        self.pref.setValue("split", self.split.saveState())
        self.pref.setValue("left", not self.left.isHidden())
        self.pref.setValue("right", not self.settings.isHidden())
        self.pref.sync()
        event.accept()


def main():
    cv2.setNumThreads(3)
    app = QApplication(sys.argv)
    app.setApplicationName("TRACE")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    return app.exec()
