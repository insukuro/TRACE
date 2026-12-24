from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path


class ReplayReadError(Exception):
    pass


class ReplayReader:
    """Restricted reader for the audited replay archive format."""

    def __init__(self, replay_zip: Path, playlist_json: Path):
        self.replay_zip = Path(replay_zip)
        self.playlist_json = Path(playlist_json)

    @staticmethod
    def _zigzag_varint(data: bytes, pos: int) -> tuple[int, int]:
        value = 0
        for shift in range(0, 70, 7):
            if pos >= len(data):
                raise ReplayReadError("unexpected end of binary data")
            byte = data[pos]
            pos += 1
            value |= (byte & 0x7f) << shift
            if byte < 0x80:
                return (value >> 1) ^ -(value & 1), pos
        raise ReplayReadError("invalid varint")

    def read_playlist(self) -> dict:
        try:
            with self.playlist_json.open("r", encoding="utf-8") as handle:
                document = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ReplayReadError(f"cannot read playlist: {exc}") from exc
        playlist = document.get("playlist")
        if not isinstance(playlist, list):
            raise ReplayReadError("playlist has no list 'playlist'")
        return document

    def inspect_archive(self) -> list[str]:
        if not self.replay_zip.exists():
            raise ReplayReadError(f"archive not found: {self.replay_zip}")
        try:
            with zipfile.ZipFile(self.replay_zip) as archive:
                names = archive.namelist()
                duplicates = sorted({name for name in names if names.count(name) > 1})
                if duplicates:
                    raise ReplayReadError("duplicate ZIP entries: " + ", ".join(duplicates))
                return names
        except zipfile.BadZipFile as exc:
            raise ReplayReadError(f"invalid ZIP archive: {exc}") from exc

    def pair(self, data: bytes, pos: int) -> tuple[list[float], list[list[float]], int]:
        from .audited_decoder import AuditedReader, AuditedDecodeError
        reader = AuditedReader(data)
        reader.position = pos
        try:
            t, v = reader.pair()
            return t, list(map(list, v)), reader.position
        except AuditedDecodeError as exc:
            raise ReplayReadError(str(exc)) from exc
