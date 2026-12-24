"""Private, local data store. No pickle or executable objects."""
from math import isfinite
import csv
import json
import sqlite3
import zlib
import platform
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from importlib.metadata import version
from .. import __version__
from .dataset import DatasetRecord


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root/"trace.sqlite"
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS library(uuid TEXT PRIMARY KEY, metadata TEXT, avro BLOB);
            CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY,stamp TEXT, uuid TEXT,summary TEXT, frames BLOB);
            CREATE TABLE IF NOT EXISTS profiles(name TEXT PRIMARY KEY,config TEXT);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, records):
        with self.connect() as db:
            for r in records:
                db.execute("INSERT OR REPLACE INTO library VALUES(?,?,?)",
                           (r.uuid, encode(r.metadata), r.avro_data))

    def records(self):
        with self.connect() as db:
            for uuid, meta, raw in db.execute("SELECT * FROM library ORDER BY rowid"):
                m = json.loads(meta)
                yield DatasetRecord(uuid, m["taskId"], m["taskName"], uuid+".avro", m, raw)

    def save(self, result, frames):
        result["versions"] = {"trace": __version__, "python": platform.python_version(), **{
            p: version(p) for p in ("numpy", "opencv-python-headless", "scipy", "PySide6", "moderngl")}}
        data = zlib.compress(encode(frames).encode(), 2)
        with self.connect() as db:
            return db.execute("INSERT INTO runs(stamp,uuid,summary,frames) VALUES(?,?,?,?)",
                              (datetime.now().isoformat(timespec="seconds"), result["uuid"], encode(result), data)).lastrowid

    def history(self, uuid):
        with self.connect() as db:
            return [(i, t, json.loads(j)) for i, t, j in db.execute("SELECT id,stamp,summary FROM runs WHERE uuid=? ORDER BY id DESC", (uuid,))]

    def frames(self, ident):
        with self.connect() as db:
            return json.loads(zlib.decompress(db.execute("SELECT frames FROM runs WHERE id=?", (ident,)).fetchone()[0]))

    def profiles(self):
        with self.connect() as db:
            return {k: json.loads(v) for k, v in db.execute("SELECT * FROM profiles")}

    def profile(self, name, config):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO profiles VALUES(?,?)", (name, encode(config)))


def export(path, result, frames, series):
    p = Path(path).with_suffix(".json")
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with p.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["Метрика", "Human", "Human-like", "Разница"])
        for name, (h, m) in result["metrics"].items():
            w.writerow([name, h, m, m-h if result["eligible"] and h is not None and m is not None else ""])
        for name, v in result["stats"].items():
            w.writerow([name, None, v])
        for name in ("uuid", "protocol", "status", "eligible", "reason", "coverage"):
            w.writerow([name, result[name]])
    with p.with_name(p.stem+"_ticks.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["t", "pitch", "yaw", "track", "eligible", "cv_ms", *series])
        for i in range(max(len(frames), 7200)):
            f = frames[i] if i < len(frames) else {}
            w.writerow([i/120, *f.get("aim", (None, None)), f.get("target"), f.get("valid"), f.get("latency"),
                       *[a[i] if i < len(a) and isfinite(a[i]) else None for a in series.values()]])
