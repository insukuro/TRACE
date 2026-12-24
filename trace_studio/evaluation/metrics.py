from math import isfinite


def work_metrics(human_time: float, model_time: float, human_hits: int, model_hits: int,
                 _human_target: int, model_target: int) -> dict:
    if human_time <= 0 or human_hits <= 0:
        return {"status": "нет данных", "reason": "нулевой или отсутствующий объём данных"}
    if model_hits < model_target:
        return {"status": "DNF", "human_hits": human_hits, "model_hits": model_hits,
                "target": model_target}
    if not isfinite(human_time) or not isfinite(model_time) or model_time <= 0:
        raise ValueError("times must be finite and positive")
    speedup = human_time / model_time
    return {"status": "данные", "acceleration": speedup,
            "time_saving_percent": 100 * (1 - model_time / human_time)}


def time_metrics(human_seconds: float, model_seconds: float, coverage: float) -> dict:
    if coverage < 1.0:
        return {"status": "partial", "coverage": coverage,
                "reason": "разрыв общей сетки исключён или покрытие неполное"}
    return {"status": "данные", "human_seconds": human_seconds,
            "model_seconds": model_seconds,
            "difference_percentage_points": (model_seconds - human_seconds) * 100 / 60}
