"""
lane_controller.py — turn a lane error into wheel commands (pure, testable).

This is the BRAIN of lane-following. It takes the normalized cross-track error
from cv_core.lane_offset(...)["error_norm"] and produces a (linear, angular)
velocity command. Your friend imports this in the ROS control node and publishes
the result as a geometry_msgs/Twist on /cmd_vel — so what you reason about here
is exactly what runs on the robot.

THREE concepts you're learning:

1) PID steering.  We steer to drive the error to zero.
     P (proportional): steer harder the further off-center you are.
     D (derivative):   damp the correction so you don't overshoot/oscillate.
     I (integral):     remove steady drift. For lane-following it's usually 0
                       (PD is enough) and I causes windup, so it's off by default.

2) Sign convention (get this wrong and the robot drives off the track):
     cv_core error_norm > 0  =>  lane center is to the RIGHT  =>  steer RIGHT.
     In ROS/REP-103, angular.z > 0 turns LEFT (CCW). So:  angular.z = -(PID).

3) Curvature/effort-adaptive speed.  Fixed speed is either too slow on straights
   or too fast in curves. We slow down in proportion to how hard we're steering
   (and to lane curvature if available), so the robot is fast on straights and
   controlled in curves. This single idea beats the tutorial baseline on time.

The controller is frame-rate INDEPENDENT: I and D are scaled by dt, so it behaves
the same whether the vision loop runs at 10 Hz or 30 Hz (important: a controller
tuned on a fast machine must not misbehave on a slow one).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class LaneControllerConfig:
    # --- steering PID (start with PD; tune Kp first, then Kd) ---
    kp: float = 1.2
    ki: float = 0.0
    kd: float = 0.15
    i_clamp: float = 0.5          # anti-windup: max |integral term|

    # --- speed (TurtleBot3 Waffle Pi: max lin 0.26 m/s, max ang ~1.82 rad/s) ---
    base_speed: float = 0.18      # cruise speed on a straight (m/s)
    min_speed: float = 0.06       # never crawl slower than this while driving
    max_speed: float = 0.22
    max_ang: float = 2.0          # clamp on angular.z (rad/s)
    slow_gain: float = 0.7        # how aggressively to slow when steering (0..1)
    curv_ref: float = 1.0         # curvature that counts as "full slow" (if provided)

    # --- lane-lost recovery ---
    recovery_speed: float = 0.04  # crawl while searching
    recovery_turn: float = 0.6    # rad/s turn toward where the lane was last seen
    lost_stop_after: int = 15     # after this many consecutive lost frames, stop


@dataclass
class LaneController:
    cfg: LaneControllerConfig = field(default_factory=LaneControllerConfig)
    _prev_error: float = 0.0
    _integral: float = 0.0
    _last_error_sign: float = 1.0  # remembers which way the lane was, for recovery
    _lost_count: int = 0

    def reset(self) -> None:
        self._prev_error = 0.0
        self._integral = 0.0
        self._lost_count = 0

    @staticmethod
    def _clamp(v: float, lo: float, hi: float) -> float:
        return lo if v < lo else hi if v > hi else v

    def update(
        self,
        error_norm: Optional[float],
        dt: float,
        curvature: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Return (linear_x, angular_z).

        error_norm : from cv_core.lane_offset(); None means LANE LOST.
        dt         : seconds since last update (must be > 0).
        curvature  : optional lane curvature magnitude (any consistent unit).
        """
        cfg = self.cfg
        dt = max(dt, 1e-3)  # guard against zero/negative dt

        # ---- lane lost -> recovery behavior ----
        if error_norm is None:
            self._lost_count += 1
            self._integral = 0.0  # don't accumulate while blind
            if self._lost_count >= cfg.lost_stop_after:
                return 0.0, 0.0   # give up gracefully (lets a human nudge / FSM react)
            # crawl forward, turn back toward the side the lane was last on
            return cfg.recovery_speed, self._last_error_sign * -cfg.recovery_turn
        self._lost_count = 0
        self._last_error_sign = 1.0 if error_norm >= 0 else -1.0

        # ---- PID on cross-track error ----
        p = cfg.kp * error_norm
        self._integral = self._clamp(
            self._integral + error_norm * dt, -cfg.i_clamp / max(cfg.ki, 1e-9), cfg.i_clamp / max(cfg.ki, 1e-9)
        ) if cfg.ki > 0 else 0.0
        i = cfg.ki * self._integral
        d = cfg.kd * (error_norm - self._prev_error) / dt
        self._prev_error = error_norm

        steer = p + i + d
        angular_z = self._clamp(-steer, -cfg.max_ang, cfg.max_ang)  # note the minus (sign convention)

        # ---- adaptive speed: slow with steering effort and/or curvature ----
        effort = abs(angular_z) / cfg.max_ang
        curve_term = 0.0 if curvature is None else min(1.0, abs(curvature) / max(cfg.curv_ref, 1e-9))
        slow = max(effort, curve_term)  # whichever says "slow down" more
        linear_x = cfg.base_speed * (1.0 - cfg.slow_gain * slow)
        linear_x = self._clamp(linear_x, cfg.min_speed, cfg.max_speed)

        return linear_x, angular_z
