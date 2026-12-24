from pathlib import Path
import zipfile

import py7zr

from trace_studio.io.dataset import load_dataset


def test_workspace_dataset_manifest():
    root = Path(__file__).parents[1]
    playlist = root / "Voltaic Valorant Med Benchmarks S1_Playlist.json"
    manifest = load_dataset(root / "replays.zip", playlist)
    assert len(manifest.records) == 21
    assert not manifest.warnings


def test_seven_archive_formats(tmp_path):
    root = Path(__file__).parents[1]
    playlist = root / "Voltaic Valorant Med Benchmarks S1_Playlist.json"
    for suffix in (".7z", ".7zp"):
        archive_path = tmp_path / ("replays" + suffix)
        with zipfile.ZipFile(root / "replays.zip") as source:
            with py7zr.SevenZipFile(archive_path, "w") as target:
                for name in source.namelist():
                    target.writestr(source.read(name), name)
        manifest = load_dataset(archive_path, playlist)
        assert len(manifest.records) == 21
        assert not manifest.warnings
