from __future__ import annotations

import struct
import math
from dataclasses import dataclass


class AuditedDecodeError(Exception):
    pass


@dataclass
class AuditedReplay:
    camera_position: tuple[list[float], list[tuple[float, float, float]]]
    camera_angles: tuple[list[float], list[tuple[float, float, float]]]
    objects: list[dict]
    events: list[tuple[float, int, int, int, int, bytes | None]]
    tail_bytes: int


class AuditedReader:
    def __init__(self, data: bytes):
        self.data = data
        self.position = 0

    def num(self) -> int:
        value = 0
        shift = 0
        while True:
            if self.position >= len(self.data):
                raise AuditedDecodeError("unexpected end of varint")
            byte = self.data[self.position]
            self.position += 1
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return (value >> 1) ^ -(value & 1)
            shift += 7
            if shift >= 70:
                raise AuditedDecodeError("invalid varint")

    def float_array(self, dimensions: int = 1):
        count = self.num()
        if count == 0:
            return []
        if count < 0 or self.position + count * 4 * dimensions > len(self.data):
            raise AuditedDecodeError("invalid float array length")
        fmt = "<" + ("f" if dimensions == 1 else str(dimensions) + "f")
        result: list = [struct.unpack_from(fmt, self.data, self.position + i * 4 * dimensions)
                  for i in range(count)]
        if not all(math.isfinite(x) for row in result for x in row):
            raise AuditedDecodeError("nonfinite float")
        if dimensions == 1:
            result = [item[0] for item in result]
        self.position += count * 4 * dimensions
        if self.num() != 0:
            raise AuditedDecodeError("missing array terminator")
        return result

    def pair(self) -> tuple[list[float], list[tuple[float, float, float]]]:
        times = self.float_array()
        values = self.float_array(3)
        if len(times) != len(values):
            raise AuditedDecodeError("pair lengths differ")
        if any(a > b for a, b in zip(times, times[1:])):
            raise AuditedDecodeError("unordered time")
        return times, values

    def require(self, count: int):
        if count < 0 or self.position + count > len(self.data):
            raise AuditedDecodeError("unexpected end of section")

    def reset(self):
        self.position = 0

    def camera_pairs(self):
        camera_position = self.pair()
        camera_angles = self.pair()
        return camera_position, camera_angles

    def after_camera_layout(self):
        self.pair()
        animation_times = self.float_array()
        string_count = self.num()
        if string_count != len(animation_times):
            raise AuditedDecodeError("animation/label count mismatch")
        for _ in range(string_count):
            length = self.num()
            self.require(length + 4)
            self.data[self.position:self.position+length].decode("utf8")
            self.position += length + 4
        if string_count:
            if self.num() != 0:
                raise AuditedDecodeError("missing animation terminator")
        for _ in range(2):
            self.float_array()
            self.float_array()
        return self.num()

    def target(self):
        target_id = self.num()
        code = self.num()
        self.require(12)
        start, end, extra = struct.unpack_from("<3f", self.data, self.position)
        self.position += 12
        if not all(map(math.isfinite, (start, end, extra))) or start < 0 or (end != -1 and end < start):
            raise AuditedDecodeError("invalid lifetime")
        pairs = []
        for _ in range(3):
            pairs.append(self.pair())
        self.float_array()
        rgba_count = self.count()
        for _ in range(rgba_count):
            self.float_array(4)
        if self.num() != 0:
            raise AuditedDecodeError("missing target terminator")
        self.float_array()
        self.float_array()
        self.float_array()
        service_count = self.count()
        for _ in range(service_count):
            self.num()
        if self.num() != 0:
            raise AuditedDecodeError("missing target service terminator")
        return {"id": target_id, "code": code, "start": start, "end": end,
                "extra": extra, "pairs": pairs}

    def count(self, minimum=1):
        n = self.num()
        if n < 0 or n > min(1_000_000, (len(self.data)-self.position)//minimum):
            raise AuditedDecodeError("invalid count or unsupported block")
        return n

    def decode(self) -> AuditedReplay:
        try:
            self.reset()
            return self._decode()
        except (AuditedDecodeError, UnicodeError, struct.error) as exc:
            raise AuditedDecodeError(f"AVRO @{self.position}: {exc}") from exc

    def _decode(self):
        camera_position, camera_angles = self.camera_pairs()
        marker = self.after_camera_layout()
        if marker != 1:
            raise AuditedDecodeError("unsupported object-section marker")
        if self.data[self.position:self.position+9] != bytes.fromhex("00 00 00 00 00 02 01 00 00"):
            raise AuditedDecodeError("unknown service block")
        self.position += 9
        object_count = self.count(20)
        objects = [self.target() for _ in range(object_count)]
        if len({o["id"] for o in objects}) != object_count or not camera_position[0] or not camera_angles[0]:
            raise AuditedDecodeError("duplicate ID or missing camera")
        objects.sort(key=lambda item: (item["start"], item["id"]))

        if self.num() != 0:
            raise AuditedDecodeError("missing events section marker")
        event_count = self.count(8)
        events = []
        for _ in range(event_count):
            self.require(4)
            timestamp = struct.unpack_from("<f", self.data, self.position)[0]
            self.position += 4
            if not math.isfinite(timestamp) or (events and events[-1][0] > timestamp):
                raise AuditedDecodeError("invalid event time")
            kind = self.num()
            a = self.num()
            b = self.num()
            branch = self.num()
            payload = None
            if branch == 1:
                length = self.num()
                if length < 0:
                    raise AuditedDecodeError("negative event payload")
                self.require(length)
                payload = self.data[self.position:self.position + length]
                self.position += length
            elif branch != 0:
                raise AuditedDecodeError("invalid event branch")
            events.append((timestamp, kind, a, b, branch, payload))
        if self.num() != 0:
            raise AuditedDecodeError("missing events terminator")
        return AuditedReplay(camera_position, camera_angles, objects, events,
                             len(self.data) - self.position)
