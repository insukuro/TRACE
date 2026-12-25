import csv
import json
from pathlib import Path
from collections import Counter
import os
import numpy as np
import pytest
import cv2
from trace_studio.domain.config import DEFAULTS
from trace_studio.io.dataset import load_dataset
from trace_studio.io.storage import Store, export
from trace_studio.io.audited_decoder import AuditedReader, AuditedDecodeError
from trace_studio.render.simulation import ReplaySimulation, interpolate, axes, assess
from trace_studio.render.raster import render
from trace_studio.evaluation.experiment import Experiment
from trace_studio.vision.tracking import Tracker

ROOT = Path(__file__).parents[1]
PLAYLIST = next(ROOT.glob("*Playlist.json"))


@pytest.fixture(scope="module", name="sims")
def replay_simulations():
    cv2.setNumThreads(3)
    return [ReplaySimulation.load(r) for r in load_dataset(ROOT/"replays.zip", PLAYLIST).records]


def test_all_audit_fields(sims):
    with open(ROOT/"audit.csv", encoding="utf-8-sig") as file:
        rows = list(csv.reader(file))[1:]
    assert len(rows) == len(sims) == 21
    for i, (s, row) in enumerate(zip(sims, rows), 1):
        m = s.record.metadata
        perf = m["performanceData"]
        c = Counter(e[1] for e in s.data.events)
        observed = [i, s.name, len(s.tracks), perf["targetsTotal"], int(perf["hitsTotal"]), perf["killTotal"], c[8], c[3], c[5],
                    len(s.kills), round(
                        s.kills[-1][0], 4) if s.kills else "", sum(len(a.position[0]) == 1 for a in s.tracks.values()),
                    int(m["score"]), perf["shotsTotal"], len(s.data.camera_angles[0]), len(s.data.events),
                    s.data.tail_bytes, s.record.uuid, s.record.task_id]
        assert list(map(str, observed)) == row


def test_geometry_all_rows(sims):
    with open(ROOT/"geometry.csv", encoding="utf-8-sig") as file:
        expected = list(csv.reader(file))[1:]
    observed = []
    for i in [14, 12, 6, 4]:
        s = sims[i-1]
        ts, ang = s.data.camera_angles
        for t, k in s.hits:
            j = np.abs(np.array(ts)-t).argmin()
            ray = axes(*ang[j][:2])[2]
            tr = s.tracks[k]
            v = np.subtract(tr.position[1][0], s.data.camera_position[1][0])
            assert ray@v > 0
            observed.append([i, t, 8, k, np.linalg.norm(np.cross(ray, v))/tr.scale[1][0][0], 1000*(ts[j]-t)])
    np.testing.assert_allclose(observed, np.array(expected, float), atol=5e-6)
    assert sum(x[4] <= 1 for x in observed) == 1398


def test_lifetimes_and_protocols(sims):
    s = sims[13]
    assert len(s.balls(0)) == 2 and len(s.refills) == 115
    t, ident = s.kills[0]
    assert ident not in {x[0] for x in s.balls(t)}
    assert len(s.balls(t)) == 1 and len(s.balls(t+.02)) == 2
    assert all(0 <= delay <= .02 for delay, _ in s.refills)
    assert s.report.eligible and sims[11].report.eligible and sims[5].runnable
    assert not sims[5].report.eligible and len(sims[5].initial) == 4 and len(sims[5].refills) == 96
    assert sum(sims[17].raw_checks) == 0
    assert len(sims[17].ray_checks) == sum(sims[17].ray_checks) == 2097
    assert not sims[17].report.eligible and sims[17].runnable
    assert sims[19].report.eligible
    assert len(sims[6].ids) == 87
    assert interpolate(([0, 1], [(359,), (1,)]), .5, True)[0] % 360 == 0
    assert not assess([(1, (0, 0, -1), .2)], (0, 0))[1]


def test_import_and_errors(tmp_path, sims):
    r = sims[13].record
    for name in ("alpha", "beta"):
        (tmp_path/(name+".json")).write_text(json.dumps(r.metadata))
        (tmp_path/(name+".avro")).write_bytes(r.avro_data)
    (tmp_path/"alone.json").write_text(json.dumps(r.metadata))
    dataset = load_dataset(tmp_path, PLAYLIST)
    assert len(dataset.records) == 2 and len(dataset.warnings) == 1
    assert len(load_dataset(tmp_path/"alpha.avro", PLAYLIST).records) == 1
    with pytest.raises(AuditedDecodeError, match="@"):
        AuditedReader(r.avro_data[:100]).decode()
    dataset.records[0].metadata["taskVersion"] = "unknown"
    assert not ReplaySimulation.load(dataset.records[0]).runnable


def test_fixed_ticks_and_storage(tmp_path, sims):
    a = Experiment(sims[13], DEFAULTS | {"timeout": 1, "periphery": False})
    b = Experiment(sims[13], a.c)
    for _ in range(120):
        a.tick()
    for _ in range(12):
        for _ in range(10):
            b.tick()
    assert a.hits == b.hits and a.hits
    assert [f["aim"] for f in a.frames] == [f["aim"] for f in b.frames]
    result = a.result()
    assert result["status"] == "DNF" and "acceleration" not in result["stats"]
    db = Store(tmp_path)
    db.add([sims[13].record])
    run = db.save(result, a.frames)
    assert db.frames(run)[-1]["aim"] == list(a.frames[-1]["aim"])
    export(tmp_path/"demo.json", result, a.frames, {})
    assert json.loads((tmp_path/"demo.json").read_text())["uuid"] == next(db.records()).uuid
    assert (tmp_path/"demo_ticks.csv").exists()


def test_no_hidden_labels_and_loss():
    c = DEFAULTS | {"periphery": False, "flow": True, "kalman": True}
    a, b = Tracker(c), Tracker(c)

    def frame(i):
        return render([(i, (0, 0, 10), .3)], (0, 0), c)
    blank = render([], (0, 0), c)
    first = a.observe(frame(4), (0, 0), 0)[0]
    assert first == b.observe(frame(99), (0, 0), 0)[0]
    a.observe(blank, (0, 0), 2)
    assert a.observe(frame(42), (0, 0), 4)[0][0]["id"] == first[0]["id"]
    a.observe(blank, (0, 0), 26)
    assert a.observe(frame(42), (0, 0), 28)[0][0]["id"] != first[0]["id"]


@pytest.mark.skipif(not os.getenv("TRACE_FULL"), reason="Set TRACE_FULL=1 for full 60 s runs")
@pytest.mark.parametrize("i", [13, 17, 6, 19, 5])
def test_three_protocols(sims, i):
    e = Experiment(sims[i], DEFAULTS)
    while not e.done:
        e.tick()
    r = e.result()
    assert 0 < r["coverage"] <= 1
    if i == 13:
        assert len(e.hits) == 115
        assert not e.ambiguous or not r["eligible"]
    elif i == 19:
        assert r["eligible"] and len(e.frames) == 7200
        assert sum(x["model_in"] for x in e.frames) > 3600
        assert sum(x["tracks"] != [] for x in e.frames[-120:]) > 60
    elif i == 5:
        assert not r["eligible"] and "acceleration" not in r["stats"]
        assert len(e.hits) == 96
    else:
        assert len(e.frames) == 7200 and not r["eligible"]


def test_crossing_motion_and_boundaries():
    from trace_studio.motion.controller import Motor
    c = DEFAULTS | {"periphery": False, "morph": False}
    tracker = Tracker(c)
    motor = Motor(c, False)
    first = None
    visible = []
    for k in range(10):
        x = -.9+.2*k
        rgb = render([(8, (x, 0, 10), .07), (9, (-x, 0, 10), .07)], (0, 0), c)
        visible, mask = tracker.observe(rgb, (0, 0), k*2)
        assert len(visible) == 2
        if not k:
            first = min(visible, key=lambda a: a["centroid"][0])["id"]
        assert not motor.tick(k/60, visible, mask, True)
    assert max(visible, key=lambda a: a["centroid"][0])["id"] == first


def test_time_shared_intervals(sims):
    from trace_studio.evaluation.experiment import holding
    frames = [dict(valid=i % 2 == 0, inside=i % 4 == 0) for i in range(7200)]
    assert holding(frames, "inside") == (1800, 0, None)
    a = Experiment(sims[19], DEFAULTS | {"periphery": False, "predict": False})
    b = Experiment(sims[19], DEFAULTS | {"periphery": False, "predict": True})
    for i in range(60):
        a.tick()
        b.tick()
        assert a.frames[i]["pool"] == b.frames[i]["pool"]
        assert a.frames[i]["human_error"] == b.frames[i]["human_error"]


def test_window_details(sims):
    run = Experiment(sims[6], DEFAULTS | {"periphery": False})
    for _ in range(120):
        run.tick()
    report = run.result()
    assert len(report["windows"]) == 174
    assert any(row["human"] is not None for row in report["windows"])
    assert not report["eligible"]


def test_angle_track_seeks_behind_and_locks(sims):
    assert DEFAULTS["flow"]
    run = Experiment(sims[19], DEFAULTS)
    for _ in range(360):
        run.tick()
    assert not run.frames[0]["tracks"]
    assert any(x["state"] == "Поиск" for x in run.frames)
    assert any(x["state"] == "Сопровождение" for x in run.frames)
    assert sum(x["model_in"] for x in run.frames[-120:]) > 60
    assert any(t["flow"] is not None for x in run.frames for t in x["tracks"])
    angles = np.unwrap(np.deg2rad([x["aim"][1] for x in run.frames]))
    assert np.max(np.abs(np.diff(angles))) <= np.deg2rad(DEFAULTS["vmax_deg_s"]/120)+1e-8
    assert np.ptp(angles) > np.pi/2


def test_search_after_loss_uses_no_world_data():
    from trace_studio.motion.controller import Motor
    c = DEFAULTS | {"reaction_ms": 100, "jitter_ms": 0}
    m = Motor(c, True)
    a = dict(id=7, pos=(0, 3), future=(0, 3), vel=(0, 0), width=1., first=0)
    for i in range(60):
        m.tick(i/120, [a], None, i % 2 == 0)
    ready = m.ready
    m.tick(.5, [], None, True)
    assert m.state == "Краткая потеря"
    m.tick(.55, [a], None, True)
    assert m.ready == ready and m.state == "Сопровождение"
    for i in range(67, 151):
        m.tick(i/120, [], None, i % 2 == 0)
    assert m.state == "Поиск" and m.target is None and abs(m.velocity[1]) > 0
