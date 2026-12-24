from dataclasses import dataclass


WORK_TASKS = {"Micro 2 Sphere", "Angelic Click", "Fourshot Adaptive"}
TIME_TASKS = {"Controlstrafes", "Angle Track", "Adjust Track"}
WINDOWS_TASKS = {
    "1w1t", "Widereflex", "Peekshot", "Micropace", "Microcluster",
    "Floatshot", "Angleshot", "Adjustshot", "Miniphase", "Microshot",
    "Angleshot Micro", "DotTS", "MiniTS", "Skyclick Multi", "Peektrack",
}


@dataclass
class ProtocolResult:
    protocol: str
    eligible: bool
    reason: str
    coverage: float | None = None


def normalize_task(task_name: str) -> str:
    return task_name.replace("VT ", "").replace(" VALORANT", "").strip()


def classify_protocol(task_name: str) -> ProtocolResult:
    name = normalize_task(task_name)
    for code, names in (("WORK", WORK_TASKS), ("TIME", TIME_TASKS), ("WINDOWS", WINDOWS_TASKS)):
        if name in names:
            return ProtocolResult(code, False, "Требуется проверка записи")
    return ProtocolResult("replay_only", False, "Механика неизвестна")


SCENARIOS = {
    "CsLevel.Lowgravity56.VT Float.RSM61S": "Floatshot",
    "CsLevel.Lowgravity56.VT Angle.ROAHK9": "Angleshot",
    "CsLevel.Lowgravity56.VT Adjus.RTUQMP": "Adjustshot",
    "CsLevel.Lowgravity56.VT DotTS.ROCEC8": "DotTS",
    "CsLevel.Lowgravity56.VT Mini .RO6WXU": "Miniphase",
    "CsLevel.Lowgravity56.VT Fours.RO4LXQ": "Fourshot Adaptive",
    "CsLevel.Lowgravity56.VT 1w1t .ROCDJW": "1w1t",
    "CsLevel.Lowgravity56.VT Wider.ROEHBY": "Widereflex",
    "CsLevel.Lowgravity56.VT Micro.ROI47X": "Microshot",
    "CsLevel.Lowgravity56.VT Angle.ROG6UF": "Angleshot Micro",
    "CsLevel.Lowgravity56.VT Skycl.RONRPF": "Skyclick Multi",
    "CsLevel.EmpireDeadman.VT Angel.RSOD4F": "Angelic Click",
    "CsLevel.Lowgravity56.VT MiniT.RSM6Z5": "MiniTS",
    "CsLevel.Lowgravity56.VT Micro.RSM7Y0": "Micro 2 Sphere",
    "CsLevel.Lowgravity56.VT Peeks.ROCNDN": "Peekshot",
    "CsLevel.Lowgravity56.VT Micro.RTUMO2": "Micropace",
    "CsLevel.Lowgravity56.VT Micro.ROLMYC": "Microcluster",
    "CsLevel.Lowgravity56.VT Contr.RU7INB": "Controlstrafes",
    "CsLevel.Lowgravity56.VT Peekt.ROLVU0": "Peektrack",
    "CsLevel.EmpireDeadman.VT Angle.RSOCTO": "Angle Track",
    "CsLevel.Lowgravity56.VT Adjus.ROJETY": "Adjust Track"
}
