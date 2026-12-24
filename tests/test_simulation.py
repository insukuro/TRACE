import zipfile

from trace_studio.render.simulation import ReplaySimulation


def test_simulation_uses_record_data():
    with zipfile.ZipFile("replays.zip") as archive:
        avro_name = next(name for name in archive.namelist() if name.endswith(".avro") )
        data = archive.read(avro_name)
    simulation = ReplaySimulation(data, 60)
    frame = simulation.frame(0)
    assert frame.time == 0
    assert isinstance(frame.human_targets, list)
    assert frame.human_targets == frame.model_targets


def test_simulation_does_not_extrapolate():
    simulation = ReplaySimulation(b"", 60)
    frame = simulation.step(120)
    assert frame.time == 60
