import numpy as np

from trace_studio.evaluation.protocols import classify_protocol
from trace_studio.motion.controller import HumanLikeController, smoothstep5
from trace_studio.vision.detector import hsv_detections


def test_protocols():
    assert classify_protocol("VT Micro 2 Sphere VALORANT").protocol == "WORK"
    assert classify_protocol("VT Controlstrafes VALORANT").protocol == "TIME"
    assert classify_protocol("VT unknown VALORANT").protocol == "replay_only"


def test_smoothstep_endpoints():
    assert smoothstep5(0) == 0
    assert smoothstep5(1) == 1
    controller = HumanLikeController()
    assert controller.command(10, 0) == 0


def test_hsv_detector():
    frame = np.full((20, 20, 3), (255, 0, 0), dtype=np.uint8)
    mask, detections = hsv_detections(frame, (170, 100, 100), (10, 255, 255))
    assert mask.shape == (20, 20)
    assert detections
