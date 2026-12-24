from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import py7zr


@dataclass
class DatasetRecord:
    uuid: str
    task_id: str
    task_name: str
    avro_name: str
    metadata: dict
    avro_data: bytes


@dataclass
class DatasetManifest:
    records: list[DatasetRecord]
    warnings: list[str]


class DatasetError(Exception):
    pass


LIMIT = 64 * 1024**2
TOTAL = 512 * 1024**2


def check_entries(entries):
    if len(entries) > 4096 or sum(n for _, n in entries) > TOTAL:
        raise DatasetError("Превышен лимит набора")
    seen = set()
    for name, n in entries:
        if n > LIMIT or n < 0 or Path(name).anchor or ".." in Path(name).parts:
            raise DatasetError(f"Недопустимый путь или размер {name}")
        key = Path(name).name.lower()
        if key in seen:
            raise DatasetError(f"Дубликат {key}")
        seen.add(key)


def entries(path, cancel):
    suffix = path.suffix.lower()
    if path.is_dir() or suffix in (".avro", ".json"):
        paths = ([x for x in path.rglob("*") if x.suffix.lower() in (".json", ".avro")]
                 if path.is_dir() else [x for x in (path.with_suffix(".avro"), path.with_suffix(".json")) if x.is_file()])
        check_entries([(x.name, x.stat().st_size) for x in paths])
        for x in paths:
            cancel()
            yield x.name, x.read_bytes()
        return
    if suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            files = [f for f in archive.infolist() if not f.is_dir()]
            check_entries([(f.filename, f.file_size) for f in files])
            for f in files:
                cancel()
                if Path(f.filename).suffix.lower() not in (".avro", ".json"):
                    continue
                with archive.open(f) as stream:
                    yield f.filename, stream.read(LIMIT+1)
        return

    if suffix in {".7z", ".7zp"}:
        try:
            class RetainedBytesIO(io.BytesIO):
                def write(self, data):
                    cancel()
                    if self.tell()+len(data) > LIMIT:
                        raise DatasetError("Лимит файла")
                    return super().write(data)

                def close(self):
                    pass

            class MemoryFactory(py7zr.WriterFactory):
                def __init__(self):
                    self.streams = {}

                def create(self, filename):  # type: ignore[override]
                    stream = RetainedBytesIO()
                    self.streams[filename] = stream
                    return stream

            factory = MemoryFactory()
            archive_dynamic: Any = py7zr.SevenZipFile(path, mode="r")
            try:
                check_entries([(x.filename, x.uncompressed or 0)
                              for x in archive_dynamic.list() if not x.is_directory])
                names = archive_dynamic.getnames()
                targets = [name for name in names if not name.endswith("/")]
                getattr(archive_dynamic, "extract")(
                    targets=targets, factory=factory
                )
                data = {name: stream.getvalue() for name, stream in factory.streams.items()}
            finally:
                archive_dynamic.close()
        except (ImportError, py7zr.Bad7zFile, py7zr.PasswordRequired) as exc:
            raise DatasetError(f"Не удалось прочитать 7z/7zp-архив: {exc}") from exc
        yield from data.items()
        return

    raise DatasetError("Поддерживаются архивы ZIP, 7Z и 7ZP")


def load_dataset(replays_archive, playlist_json, cancel=lambda: None):
    try:
        playlist = json.loads(Path(playlist_json).read_text(encoding="utf-8-sig"))["playlist"]
        if not isinstance(playlist, list):
            raise DatasetError("Неверный формат плейлиста")
        ids = [x["csContentId"] for x in playlist if isinstance(x, dict) and "csContentId" in x]
        metadata, binary, warnings = {}, {}, []
        for name, data in entries(Path(replays_archive), cancel):
            key = Path(name).stem.lower()
            if name.lower().endswith(".avro"):
                binary[key] = (name, data)
            elif name.lower().endswith(".json"):
                try:
                    obj = json.loads(data.decode("utf-8-sig"))
                    if not isinstance(obj, dict) or not isinstance(obj.get('taskId'), str):
                        warnings.append(f"{name} без taskId")
                        continue
                    if not isinstance(obj.get("taskName"), str):
                        obj["taskName"] = obj["taskId"]
                    metadata[key] = {k: obj.get(k) for k in (
                        "taskId", "taskName", "taskVersion", "analyticsVersion", "appVersion", "duration", "score", "performanceData")}
                except ValueError:
                    warnings.append(f"Повреждён JSON {name}")
        for key in metadata.keys() ^ binary.keys():
            warnings.append(f"{key} — нет пары AVRO + JSON")
        records = []
        for key, obj in metadata.items():
            if key not in binary:
                continue
            tid = obj["taskId"]
            if tid not in ids:
                warnings.append(f"{key} — вне плейлиста")
                continue
            records.append(DatasetRecord(key, tid, str(
                obj["taskName"] or tid), binary[key][0], obj, binary[key][1]))
        records.sort(key=lambda r: ids.index(r.task_id))
        return DatasetManifest(records, warnings)
    except InterruptedError:
        raise
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        raise DatasetError(f"Ошибка импорта — {exc}") from exc
