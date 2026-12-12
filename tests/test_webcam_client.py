"""Pruebas del filtro de movimiento y la cadencia del cliente de webcam."""
import numpy as np

from webcam_client import FRAME_H, FRAME_W, MotionDetector, Scheduler, parse_hours


def scene(brightness=100, seed=0, noise=1.5):
    rng = np.random.default_rng(seed)
    img = np.full((FRAME_H, FRAME_W, 3), brightness, np.float32) + rng.normal(0, noise, (FRAME_H, FRAME_W, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_static_scene_has_no_motion():
    d = MotionDetector()
    assert d.update(scene(seed=0)) is False  # inicializa referencia
    assert not any(d.update(scene(seed=i)) for i in range(1, 15))


def test_person_entering_is_motion():
    d = MotionDetector()
    for i in range(5):
        d.update(scene(seed=i))
    frame = scene(seed=9)
    frame[100:400, 200:320] = 20  # "persona" oscura
    assert d.update(frame) is True


def test_global_lighting_change_is_not_motion():
    d = MotionDetector()
    for i in range(5):
        d.update(scene(100, seed=i))
    assert d.update(scene(190, seed=7)) is False  # luces encendidas
    assert d.update(scene(190, seed=8)) is False  # y la referencia ya se adaptó


def test_mild_brightness_drift_is_compensated():
    d = MotionDetector()
    for i in range(3):
        d.update(scene(100, seed=i))
    assert d.update(scene(115, seed=5)) is False  # deriva de exposición: compensada


def test_scheduler_cadence():
    s = Scheduler(send_interval=1.5, hold=6.0, heartbeat=60.0)
    assert s.decide(0.0, False) == "heartbeat"  # primer heartbeat inmediato
    s.mark_sent(0.0)
    assert s.decide(1.0, False) is None
    assert s.decide(2.0, True) == "motion"
    s.mark_sent(2.0)
    assert s.decide(3.0, True) is None  # <1.5 s desde el último envío
    assert s.decide(3.6, False) == "motion"  # ventana de gracia activa
    s.mark_sent(3.6)
    assert s.decide(20.0, False) is None  # sin movimiento y gracia vencida
    assert s.decide(64.0, False) == "heartbeat"


def test_parse_hours():
    assert parse_hours("6-22") == (6, 22)
    import argparse, pytest
    with pytest.raises(argparse.ArgumentTypeError):
        parse_hours("22-6")
