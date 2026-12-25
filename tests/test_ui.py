"""Exercise the real widget tree against an isolated, temporary library."""
import time
from pathlib import Path
import cv2


def test_import_experiment_pause_history(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("TRACE_CPU", "1")
    from trace_studio.ui.app import MainWindow, QApplication, STYLE
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    app.setStyleSheet(STYLE)
    cv2.setNumThreads(1)
    import json
    from trace_studio.ui.app import QSettings, DEFAULTS
    pref = QSettings(str(tmp_path/"settings.ini"), QSettings.Format.IniFormat)
    pref.setValue("config", json.dumps(DEFAULTS | {"flow": False}))
    pref.sync()
    w = MainWindow(tmp_path)

    def settle():
        end = time.monotonic()+30
        while w.busy and time.monotonic() < end:
            app.processEvents()
            time.sleep(.005)
        assert not w.busy, w.status.text()

    try:
        w.show()
        settle()
        w.restore_library((Path("replays.zip"), next(Path(".").glob("*Playlist.json"))))
        settle()
        assert len(w.catalog) == 21
        w.library.setCurrentItem(list(w.items.values())[13])
        w.resize(1366, 720)
        w.settings.hide()
        w.settings.set_value("timeout", 1)
        w.settings.set_value("periphery", False)
        assert w.settings.values()["flow"] is True
        w.settings.set_value("kalman", True)
        w.calculate(False)
        settle()
        assert len(w.frames) == 120, w.status.text()
        assert w.result is not None
        assert w.result["status"] == "DNF"
        w.tabs.setCurrentIndex(1)
        w.seek(30)
        assert w.last_debug == 30
        assert all(im.img is not None for im in w.debug.images)
        w.jump(10)
        before = w.frames[10]["aim"]
        w.seek(110)
        w.seek(10)
        assert w.frames[10]["aim"] == before
        w.history.setCurrentRow(0)
        w.open_run()
        settle()
        assert tuple(w.frames[10]["aim"]) == before
        assert w.result is not None
        assert w.result["config"]["flow"]
        w.jump(1)
        w.play()
        w.pause()
        assert not w.playing
        w.settings.set_value("flow", False)
        w.calculate(False)
        settle()
        assert w.result is not None
        assert not w.result["config"]["flow"]
        w.tabs.setCurrentIndex(1)
        w.seek(30)
        assert w.debug.images[4].img is None
        w.settings.set_value("flow", True)
        w.library.setCurrentItem(list(w.items.values())[19])
        w.library.setCurrentItem(list(w.items.values())[13])
        settle()
        assert not w.frames and w.settings.values()["flow"]
        w.history.setCurrentRow(0)
        w.open_run()
        settle()
        assert not w.config["flow"] and w.settings.values()["flow"]
        w.settings.set_value("flow", False)
    finally:
        w.close()
        app.processEvents()
    reopened = MainWindow(tmp_path)
    try:
        assert reopened.settings.values()["flow"] is False
    finally:
        reopened.close()
        app.processEvents()
