from PySide6.QtCore import Qt, Signal, QPointF
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
                               QDoubleSpinBox, QSpinBox, QCheckBox, QTabWidget, QScrollArea, QColorDialog, QInputDialog, QDialog,
                               QFileDialog, QGridLayout, QSizePolicy, QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView)
from PySide6.QtGui import QPixmap, QPainter, QPen, QColor
from ..domain.config import GROUPS, DEFAULTS
from ..render.scene import qimage

BLUE = "#58a6ff"
GREEN = "#3ddc97"
STYLE = """
QWidget{background:#0b0f16;color:#e6edf3;font: 10pt "Segoe UI";}
QLabel{background:transparent;}
QLabel[muted="true"]{color:#96aac3;}
QLabel[brand="true"]{font: bold 16pt "Segoe UI";color:#77b7ff;letter-spacing:3px;}
QToolTip{background:#223047;padding:5px;color:white;}
QPushButton,QComboBox,QSpinBox,QDoubleSpinBox,QLineEdit{background:#192332;border:1px solid #29394e;padding:5px 8px;border-radius:5px;}
QPushButton:hover,QComboBox:hover{border-color:#58a6ff;background:#243955;}
QPushButton:disabled{color:#60748a;}
QPushButton[primary="true"]{background:#3479c7;color:white;font-weight:bold;}
QPushButton[primary="true"]:hover{background:#398be6;}
QTabWidget::pane{border:0;}
QTabBar::tab{padding:8px 11px;color:#91a7c0;border-bottom:2px solid #192332;}
QTabBar::tab:selected{color:#ecf6ff;border-bottom:2px solid #58a6ff;}
QTableView,QTreeView,QTextEdit,QListWidget{background:#101824;border:1px solid #202e40;border-radius:6px;gridline-color:#253548;outline:none;}
QTreeView::item,QListView::item{padding:6px 1px;}
QTreeView::item:selected,QListView::item:selected{background:#203957;color:#fff;}
QHeaderView::section{background:#182334;padding:5px;border:none;}
QSplitter::handle{background:#1b2736;}
QScrollArea{border:0;}
QProgressBar{border:1px solid #273344;text-align:center;}
QProgressBar::chunk{background:#296399;}
"""


def button(title, fn, tip=None):
    b = QPushButton(title)
    b.clicked.connect(lambda checked=False: fn())
    b.setToolTip(tip or title)
    return b


def box(horizontal=False):
    w = QWidget()
    layout = (QHBoxLayout if horizontal else QVBoxLayout)(w)
    layout.setContentsMargins(2, 2, 2, 2)
    layout.setSpacing(6)
    return w, layout


def table(head, rows):
    w = QTableWidget(len(rows), len(head))
    w.setHorizontalHeaderLabels(head)
    w.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    w.verticalHeader().hide()
    w.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    w.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            item = QTableWidgetItem(str(value))
            if j in (1, 2):
                item.setForeground(QColor(BLUE if j == 1 else GREEN))
            w.setItem(i, j, item)
    return w


class Settings(QWidget):
    applied = Signal(dict)

    def __init__(self, store):
        super().__init__()
        self.store = store
        self.fields = {}
        self.setMinimumWidth(255)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(QLabel("ПАРАМЕТРЫ ЭКСПЕРИМЕНТА"))
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        for group, params in GROUPS.items():
            body, col = box()
            for k, info in params.items():
                label, d, *_ = info
                line, l = box(True)
                text = QLabel(label)
                l.addWidget(text)
                l.addStretch()
                if isinstance(d, bool):
                    w = QCheckBox()
                elif isinstance(d, list):
                    w = QComboBox()
                    w.addItems(d)
                elif isinstance(d, str):
                    w = QPushButton()
                    w.clicked.connect(self.pick)
                else:
                    w = QDoubleSpinBox() if isinstance(d, float) else QSpinBox()
                    w.setRange(info[2], info[3])
                    w.setSuffix(info[4])
                    if isinstance(w, QDoubleSpinBox):
                        w.setSingleStep(.05 if d <= 1 else 1)
                w.setToolTip(info[-1])
                text.setToolTip(info[-1])
                self.fields[k] = w
                l.addWidget(w)
                l.addWidget(button("↺", lambda k=k: self.set_value(k, DEFAULTS[k]), "Сбросить параметр"))
                col.addWidget(line)
            col.addStretch()
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(body)
            self.tabs.addTab(scroll, group)
        self.names = QComboBox()
        self.names.addItems(["По умолчанию", *store.profiles()])
        self.names.activated.connect(lambda i: self.load(
            store.profiles().get(self.names.currentText(), DEFAULTS)))
        layout.addWidget(self.names)
        row, r = box(True)
        r.addWidget(button("Сохранить профиль", self.save))
        r.addWidget(button("Сброс", lambda: self.load(DEFAULTS)))
        layout.addWidget(row)
        layout.addWidget(button("Применить к новому запуску", lambda: self.applied.emit(self.values())))
        self.load(DEFAULTS)

    def pick(self):
        color = QColorDialog.getColor(QColor(self.fields["color"].text()), self)
        if color.isValid():
            self.set_value("color", color.name())

    def set_value(self, k, v):
        w = self.fields[k]
        if isinstance(w, QCheckBox):
            w.setChecked(v)
        elif isinstance(w, QComboBox):
            w.setCurrentText(v)
        elif isinstance(w, QPushButton):
            w.setText(v)
            w.setStyleSheet(f"border: 2px solid {v}")
        else:
            w.setValue(v)

    def load(self, c):
        for k, v in (DEFAULTS | c).items():
            if k in self.fields:
                self.set_value(k, v)

    def values(self):
        return {k: (w.isChecked() if isinstance(w, QCheckBox) else w.currentText() if isinstance(w, QComboBox)
                    else w.text() if isinstance(w, QPushButton) else w.value()) for k, w in self.fields.items()}

    def save(self):
        name, ok = QInputDialog.getText(self, "Профиль", "Название")
        if ok and name.strip() and name != "По умолчанию":
            self.store.profile(name, self.values())
            if self.names.findText(name) < 0:
                self.names.addItem(name)
            self.names.setCurrentText(name)


class Timeline(QWidget):
    seek = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(34)
        self.limit = 7200
        self.tick = 0
        self.events = [[], []]
        self.cache: list[tuple | None] = [None, None]
        self.setToolTip("Сверху Human, снизу Human-like. Красные отметки — промахи")

    def paintEvent(self, event):
        p = QPainter(self)
        unit = self.width()/max(1, self.limit)
        for i, events in enumerate(self.events):
            y = 4+i*15
            p.fillRect(0, y, self.width(), 10, QColor("#1a293c"))
            p.fillRect(0, y, int(self.tick*unit), 10, QColor("#324b69"))
            # Events are replaced as a batch. Do not redraw thousands of marks every tick.
            old = self.cache[i]
            if old is None or old[0] is not events or old[1] != unit:
                marks = QPixmap(self.width(), 10)
                marks.fill(Qt.GlobalColor.transparent)
                painter = QPainter(marks)
                color = QColor(GREEN if i else BLUE)
                miss = QColor("#ff647c")
                for t, hit in events:
                    painter.fillRect(round(t*120*unit), 0, 2, 10, color if hit else miss)
                painter.end()
                old = self.cache[i] = (events, unit, marks)
            p.drawPixmap(0, y, old[2])
        p.fillRect(int(self.tick*unit), 0, 2, 34, QColor("white"))
        p.end()

    def mousePressEvent(self, event):
        self.seek.emit(round(event.position().x()*self.limit/self.width()))

    mouseMoveEvent = mousePressEvent


class ImageLabel(QLabel):
    def __init__(self):
        super().__init__("Ожидание кадра")
        self.setMinimumSize(90, 60)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMouseTracking(True)
        self.img = None

    def show_image(self, arr):
        if arr is None:
            self.img = None
            self.setText("Поток отключён")
        else:
            self.img = qimage(arr)
            self.fit()

    def fit(self):
        if self.img:
            self.setPixmap(QPixmap.fromImage(self.img).scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        self.fit()

    def mouseMoveEvent(self, event):
        if self.img:
            pix = self.pixmap()
            x, y = [int((z-(s-a)/2)*b/max(1, a)) for z, s, a, b in zip(event.position().toTuple(),
                                                                       self.size().toTuple(), pix.size().toTuple(), self.img.size().toTuple())]
            if self.img.valid(x, y):
                color = self.img.pixelColor(x, y)
                rgb = (color.red(), color.green(), color.blue())
                self.setToolTip(f"{x} × {y}   RGB {rgb}")

    def mouseDoubleClickEvent(self, event):
        if self.img:
            dialog = QDialog(self)
            dialog.resize(960, 600)
            layout = QVBoxLayout(dialog)
            large = ImageLabel()
            large.img = self.img
            layout.addWidget(large)

            def save():
                path, _ = QFileDialog.getSaveFileName(dialog, "Сохранить кадр", "frame.png", "PNG (*.png)")
                if path and large.img is not None:
                    large.img.save(path)
            layout.addWidget(button("Сохранить PNG", save))
            dialog.exec()


class Debug(QWidget):
    def __init__(self):
        super().__init__()
        grid = QGridLayout(self)
        self.images = []
        for i, s in enumerate(["Исходный RGB", "Периферия", "Бинарная маска", "Детекция", "Оптический поток", "Трекинг и прогноз"]):
            w, col = box()
            title = QLabel(f"0{i+1}    {s}")
            if i == 4:
                self.flow_title = title
                title.setToolTip(
                    "Смещение контура между соседними кадрами, увеличено в 8 раз. Точка означает движение менее пикселя.")
            col.addWidget(title)
            img = ImageLabel()
            col.addWidget(img, 1)
            self.images.append(img)
            grid.addWidget(w, i//3, i % 3)
        self.footer = QLabel("Двойной щелчок увеличивает изображение")
        grid.addWidget(self.footer, 2, 0, 1, 3)


class SpeedTrace(QWidget):
    """Last two seconds, with a common vertical scale in both panels."""

    def __init__(self, color):
        super().__init__()
        self.setFixedHeight(64)
        self.color = color
        self.values = []
        self.setToolTip("Скорость камеры за последние 2 секунды, шкала до 500°/с")

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101824"))
        p.setPen(QColor("#263449"))
        for j in range(1, 8):
            x = round(self.width()*j/8)
            p.drawLine(x, 0, x, 64)
        p.drawLine(0, 32, self.width(), 32)
        p.setPen(QColor("#92a6bd"))
        speed = f"{self.values[-1]:.1f} °/с" if self.values else "—"
        p.drawText(9, 16, "Скорость   "+speed)
        p.setPen(QPen(QColor(self.color), 1.5))
        last = None
        for i, v in enumerate(self.values):
            q = QPointF(self.width()*(1+(i-len(self.values))/240), 61-56*min(v/500, 1))
            if last:
                p.drawLine(last, q)
            last = q
        p.end()
