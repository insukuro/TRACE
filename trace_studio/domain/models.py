from dataclasses import dataclass, field
from typing import Any


@dataclass
class ReplayDiagnostics:
    tail_bytes: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass
class Replay:
    uuid: str
    metadata: dict[str, Any]
    camera_position: list[tuple[float, tuple[float, float, float]]] = field(default_factory=list)
    tracks: dict[int, list] = field(default_factory=dict)
    events: list[tuple[float, int, int, int]] = field(default_factory=list)
    diagnostics: ReplayDiagnostics = field(default_factory=ReplayDiagnostics)


@dataclass
class Eligibility:
    protocol: str
    eligible: bool
    reason: str
    coverage: float | None = None
