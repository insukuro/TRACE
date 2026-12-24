from pathlib import Path

import pytest

from trace_studio.io.reader import ReplayReader, ReplayReadError


def test_missing_archive_is_diagnostic():
    reader = ReplayReader(Path("missing.zip"), Path("missing.json"))
    with pytest.raises(ReplayReadError, match="archive not found"):
        reader.inspect_archive()


def test_missing_archive_pair():
    reader = ReplayReader(Path("missing.zip"), Path("missing.json"))
    with pytest.raises(ReplayReadError):
        reader.pair(b"\x00", 0)
