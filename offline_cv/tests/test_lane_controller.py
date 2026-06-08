"""
Headless tests for lane_controller — proves the steering math, sign convention,
adaptive speed, clamping, anti-windup, dt-independence, and recovery BEFORE it
ever touches the robot. Run:  python tests/test_lane_controller.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lane_controller import LaneController, LaneControllerConfig  # noqa: E402


def _ctrl(**kw):
    return LaneController(cfg=LaneControllerConfig(**kw))


def test_centered_drives_straight_at_base_speed():
    c = _ctrl()
    v, w = c.update(0.0, dt=0.1)
    assert abs(w) < 1e-6
    assert abs(v - c.cfg.base_speed) < 1e-6


def test_sign_convention_positive_error_steers_right():
    # error>0 => lane center to the RIGHT => steer right => angular.z < 0
    c = _ctrl()
    c.update(0.3, dt=0.1)          # prime (derivative kick)
    v, w = c.update(0.3, dt=0.1)    # steady
    assert w < 0.0


def test_sign_convention_negative_error_steers_left():
    c = _ctrl()
    c.update(-0.3, dt=0.1)
    v, w = c.update(-0.3, dt=0.1)
    assert w > 0.0


def test_adaptive_speed_slows_in_curve():
    c = _ctrl()
    c.update(0.5, dt=0.1)
    v_curve, _ = c.update(0.5, dt=0.1)
    v_straight, _ = _ctrl().update(0.0, dt=0.1)
    assert v_curve < v_straight
    assert v_curve >= c.cfg.min_speed


def test_outputs_are_clamped():
    c = _ctrl()
    c.update(5.0, dt=0.1)
    v, w = c.update(5.0, dt=0.1)         # absurd error
    assert abs(w) <= c.cfg.max_ang + 1e-9
    assert c.cfg.min_speed - 1e-9 <= v <= c.cfg.max_speed + 1e-9
    assert abs(v - c.cfg.min_speed) < 1e-6  # full steering -> floored speed


def test_dt_independent_for_proportional():
    a = _ctrl(kd=0.0, ki=0.0)
    b = _ctrl(kd=0.0, ki=0.0)
    _, w_fast = a.update(0.4, dt=0.1), a.update(0.4, dt=0.1)
    _, w_slow = b.update(0.4, dt=0.033), b.update(0.4, dt=0.033)
    # both are the second call's result
    w_fast = a.update(0.4, dt=0.1)[1]
    w_slow = b.update(0.4, dt=0.033)[1]
    assert abs(w_fast - w_slow) < 1e-6


def test_integral_anti_windup():
    c = _ctrl(ki=0.2, kd=0.0, i_clamp=0.5)
    for _ in range(500):                 # persistent error would blow up an unclamped integral
        c.update(0.8, dt=0.1)
    i_contribution = c.cfg.ki * c._integral
    assert abs(i_contribution) <= c.cfg.i_clamp + 1e-6


def test_lane_lost_recovery_then_stop():
    c = _ctrl()
    c.update(0.4, dt=0.1)                # lane last seen on the right (+)
    v, w = c.update(None, dt=0.1)         # now lost
    assert v == c.cfg.recovery_speed
    assert w < 0.0                        # turn back toward the right (where lane was)
    # after enough lost frames, stop entirely
    for _ in range(c.cfg.lost_stop_after):
        v, w = c.update(None, dt=0.1)
    assert v == 0.0 and w == 0.0


def test_recovers_after_reacquire():
    c = _ctrl()
    for _ in range(5):
        c.update(None, dt=0.1)
    v, w = c.update(0.0, dt=0.1)          # lane found again
    assert c._lost_count == 0
    assert abs(v - c.cfg.base_speed) < 1e-6


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
