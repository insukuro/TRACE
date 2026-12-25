"""Compatibility API backed by the validated reader."""
from dataclasses import dataclass
from .audited_decoder import AuditedReader, AuditedDecodeError as DecodeError


__all__ = ["DecodeError", "ReplayTelemetry", "decode_avro", "pair"]


def pair(data, position):
    r = AuditedReader(data)
    r.position = position
    t, v = r.pair()
    return t, v, r.position


@dataclass
class ReplayTelemetry:
    camera_times: list[float]
    camera_position: list[tuple[float, float, float]]
    angle_times: list[float]
    angles: list[tuple[float, float, float]]
    object_count: int
    targets: list[dict]
    events: list[tuple[float, int, int, int]]
    tail_bytes: int


def decode_avro(data: bytes) -> ReplayTelemetry:
    d = AuditedReader(data).decode()
    return ReplayTelemetry(*d.camera_position, *d.camera_angles, len(d.objects), d.objects,
                           [e[:4] for e in d.events], d.tail_bytes)
