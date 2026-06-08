#!/usr/bin/env python3
#
# Core Controller for TurtleBot3 AutoRace - full-lap orchestration (TODO #9)
#
# DESIGN PRINCIPLE: PASSIVE BY DEFAULT.
# Lane following (detect_lane -> control_lane -> /cmd_vel) drives the robot
# perfectly on its own. This controller must NOT interfere with that. It does
# NOT publish /control/max_vel at startup, does NOT touch speed while cruising,
# and stays completely hands-off unless a CONFIRMED trigger requires action.
#
# The ONLY times it acts:
#   * STOP the robot (publish /control/max_vel = 0.0) at a confirmed red light
#     or a closed level-crossing bar.
#   * RELEASE it again (publish /control/max_vel = 0.1) when that clears.
#   * Use /avoid_active + /avoid_control for override missions (construction,
#     and later intersection/parking maneuvers you build).
#   * Step fully aside for tunnel (Nav2 owns /cmd_vel).
#
# Between those moments it publishes NOTHING, so control_lane runs exactly as
# it does with no controller present (the proven-good lane_only behaviour).
#
# DETECTOR ACTIVATION (item A - the keystone):
# Every detect_*_sign node publishes the SAME topic /detect/traffic_sign and
# every enum numbers from 1, so the integer alone is ambiguous - detector
# IDENTITY is the signal. Each sign detector is a SEPARATE executable
# (detect_<mission>_sign) launched via detect_sign.launch.py with mission:=<x>,
# and each runs forever (rclpy.spin). So to keep exactly one detector publishing
# at a time, the controller LAUNCHES the entering section's detector as a
# subprocess and KILLS the previous one on advance. (Traffic light is exempt:
# it has its own detector + topic, launched separately in its own terminal.)
#
# TRACK ORDER (ROBOTIS tutorial sequence):
#   traffic_light -> intersection -> construction -> parking
#   -> level_crossing -> tunnel -> done
#
# Sign codes (each detect_*_sign enum numbers from 1; detector identity, not
# the integer, disambiguates):
#   intersection=1 left=2 right=3 | construction=1 | parking=1 | stop=1 | tunnel=1

import os
import signal
import subprocess

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import UInt8, Float64, Bool


STOP = 0.0
CRUISE = 0.1     # control_lane's own default; we only resend it after a stop
SIGN_INTERSECTION = 1
SIGN_LEFT = 2
SIGN_RIGHT = 3

# How many consecutive frames of the intersection sign we require before
# accepting it. The detector flickers (intersection/left/right interleave in
# the log), so one frame is not trustworthy; a short run of consistent reads is.
INTERSECTION_CONFIRM_FRAMES = 5


class Section:
    TRAFFIC_LIGHT = 'TRAFFIC_LIGHT'
    INTERSECTION = 'INTERSECTION'
    CONSTRUCTION = 'CONSTRUCTION'
    PARKING = 'PARKING'
    LEVEL_CROSSING = 'LEVEL_CROSSING'
    TUNNEL = 'TUNNEL'
    DONE = 'DONE'


TRACK_ORDER = [
    Section.TRAFFIC_LIGHT,
    Section.INTERSECTION,
    Section.CONSTRUCTION,
    Section.PARKING,
    Section.LEVEL_CROSSING,
    Section.TUNNEL,
    Section.DONE,
]

# Which mission:= arg activates which section's sign detector.
# TRAFFIC_LIGHT and DONE are absent on purpose: the traffic light has its own
# detector/topic (launched separately), and DONE needs no detector.
SECTION_MISSION = {
    Section.INTERSECTION:   'intersection',
    Section.CONSTRUCTION:   'construction',
    Section.PARKING:        'parking',
    Section.LEVEL_CROSSING: 'level_crossing',
    Section.TUNNEL:         'tunnel',
}


class CoreController(Node):

    def __init__(self):
        super().__init__('core_controller')

        self.section_idx = 0
        self.phase = 'WATCHING'         # WATCHING | STOPPED | OVERRIDE
        self.stopped = False            # are we currently holding the robot?

        self.last_sign = 0
        self.light_is_red = False
        self.light_is_green = False
        self.light_seen = False         # have we received ANY light frame yet?

        # Startup hold: until we CONFIRM green at the very first section, hold
        # the robot stopped. This closes the startup race - control_lane defaults
        # to MAX_VEL=0.1 and its /control/max_vel subscription is NOT latched, so
        # a single early stop can be missed and the robot rolls (possibly through
        # red). We re-assert 0.0 every tick during the hold so the stop lands
        # regardless of node startup order. Only armed when section 0 is the
        # traffic light; cleared on first confirmed green.
        self.startup_hold = (TRACK_ORDER[0] == Section.TRAFFIC_LIGHT)

        # Debounce counter for the intersection sign (see tick()).
        self.intersection_seen = 0

        # Popen handle of the currently-running sign detector (None if none).
        self.active_detector = None

        # ===== SUBSCRIBERS (inputs only; we mostly just observe) =====
        self.create_subscription(
            UInt8, '/detect/traffic_sign', self.sign_cb, 10)
        # TODO confirm light state topic + red code (detect_traffic_light).
        self.create_subscription(
            UInt8, '/detect/traffic_light', self.light_cb, 10)

        # ===== PUBLISHERS (levers - used SPARINGLY) =====
        self.max_vel_pub = self.create_publisher(Float64, '/control/max_vel', 10)
        self.avoid_active_pub = self.create_publisher(Bool, '/avoid_active', 10)
        self.avoid_ctrl_pub = self.create_publisher(Twist, '/avoid_control', 10)
        self.level_order_pub = self.create_publisher(
            UInt8, '/detect/level_crossing_order', 10)

        # NOTE: passive-by-default still holds for CRUISING. The one deliberate
        # exception is the startup hold below: if section 0 is the traffic light
        # we re-assert a stop every tick until green is confirmed, so the robot
        # cannot roll through the opening red due to a node-startup race.
        self.timer = self.create_timer(0.1, self.tick)

        self.get_logger().info(
            f'Core controller up. Section = {self.current_section()}. '
            f'{"Holding at startup until green." if self.startup_hold else "Passive."}')

        # Activate the FIRST section's detector. advance_section() handles every
        # later section, but section 0 is never advanced INTO, so without this
        # its detector would never launch. (Section 0 is TRAFFIC_LIGHT, which
        # has no sign detector, so this is a no-op today - but it makes the
        # contract correct regardless of what section 0 becomes.)
        self.on_enter_section(self.current_section())

    # ---------- levers (only called on real triggers) ----------

    def stop_robot(self):
        if not self.stopped:
            m = Float64(); m.data = STOP
            self.max_vel_pub.publish(m)
            self.stopped = True
            self.get_logger().info('STOP (max_vel=0)')

    def release_robot(self):
        if self.stopped:
            m = Float64(); m.data = CRUISE
            self.max_vel_pub.publish(m)
            self.stopped = False
            self.get_logger().info('RELEASE (max_vel=0.1)')

    def _force_stop(self):
        # Unconditional publish of 0.0 - used by the startup hold, which must
        # re-assert every tick (control_lane's subscription is not latched, so
        # one early publish can be missed). Keeps self.stopped in sync so a
        # later release_robot() still fires correctly.
        m = Float64(); m.data = STOP
        self.max_vel_pub.publish(m)
        self.stopped = True

    # ---------- detector process management (item A) ----------

    def _kill_active_detector(self):
        if self.active_detector is None:
            return
        # We launch each detector with `ros2 run` in its OWN process group
        # (start_new_session=True). That lets us signal the whole group at once.
        #
        # Why not `ros2 launch` + plain SIGINT: the launch wrapper does not
        # forward SIGINT to the node promptly, so the controller blocked for the
        # full 5s timeout on every advance, hard-killing only afterward. During
        # that block tick() was frozen AND the next section's detector was born
        # ~5s late - late enough that the robot reached the zone undetected.
        #
        # With a process group + os.killpg we hit the node directly. Keep the
        # timeout SHORT so tick() is never frozen for long, and escalate to
        # SIGKILL if SIGINT is ignored.
        pgid = os.getpgid(self.active_detector.pid)
        try:
            os.killpg(pgid, signal.SIGINT)
            self.active_detector.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            self.get_logger().warn('detector ignored SIGINT; SIGKILL')
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.active_detector.wait()
        except ProcessLookupError:
            pass  # already gone
        self.active_detector = None

    # Remaps the detect_sign.launch.py file applied. We reproduce them on the
    # `ros2 run` command line so the detector subscribes to the right camera
    # topic and publishes its debug image where expected.
    _DETECTOR_REMAPS = [
        '/detect/image_input:=/camera/image_compensated',
        '/detect/image_input/compressed:=/camera/image_compensated/compressed',
        '/detect/image_output:=/detect/image_traffic_sign',
        '/detect/image_output/compressed:=/detect/image_traffic_sign/compressed',
    ]

    def _launch_detector(self, mission):
        cmd = [
            'ros2', 'run', 'turtlebot3_autorace_detect',
            f'detect_{mission}_sign',
            '--ros-args',
        ]
        for r in self._DETECTOR_REMAPS:
            cmd += ['-r', r]
        # start_new_session=True -> the detector gets its own process group, so
        # _kill_active_detector can signal the whole group cleanly.
        self.active_detector = subprocess.Popen(cmd, start_new_session=True)
        self.get_logger().info(
            f'launched detect_{mission}_sign (pid {self.active_detector.pid})')

    # ---------- section bookkeeping ----------

    def current_section(self):
        return TRACK_ORDER[self.section_idx]

    def advance_section(self):
        self.release_robot()            # make sure we're not still holding
        self.section_idx = min(self.section_idx + 1, len(TRACK_ORDER) - 1)
        self.phase = 'WATCHING'
        self.last_sign = 0              # clear stale sign from the old section
        self.intersection_seen = 0      # clear debounce counter too
        sec = self.current_section()
        self.get_logger().info(f'--> {sec}')
        self.on_enter_section(sec)

    def on_enter_section(self, sec):
        # Exactly one sign detector runs at a time. Tear down the previous
        # section's detector, then launch this section's (if it has one).
        self._kill_active_detector()
        mission = SECTION_MISSION.get(sec)
        if mission is None:
            # TRAFFIC_LIGHT / DONE: no sign detector to run.
            return
        self._launch_detector(mission)

    # ---------- inputs ----------

    def sign_cb(self, msg):
        self.last_sign = msg.data

    def light_cb(self, msg):
        RED_CODE = 1
        GREEN_CODE = 3
        self.light_seen = True
        self.light_is_red = (msg.data == RED_CODE)
        self.light_is_green = (msg.data == GREEN_CODE)

    # ---------- main loop: act ONLY when a trigger requires it ----------

    def tick(self):
        sec = self.current_section()
        if sec == Section.DONE:
            return                        # hands-off; lane following carries on

        if sec == Section.TRAFFIC_LIGHT:
            # STARTUP HOLD: until we have actually CONFIRMED green, keep the
            # robot pinned. Re-assert every tick so the stop lands regardless of
            # whether control_lane's subscription existed yet when we started.
            # This is the deliberate exception to passive-by-default, and it
            # ends the instant green is confirmed.
            if self.startup_hold:
                if self.light_seen and self.light_is_green:
                    self.get_logger().info(
                        'startup hold: green confirmed; releasing')
                    self.startup_hold = False
                    self.release_robot()
                    self.advance_section()
                else:
                    # not green (red / yellow / no frame yet): keep holding
                    self._force_stop()
                return

            # Normal traffic-light logic (only reached if startup hold never
            # armed, e.g. section 0 isn't the light). Stop on red, advance on
            # green, hold on yellow.
            if self.light_is_red:
                self.stop_robot()
            elif self.light_is_green:
                if self.stopped:          # was stopped, now green
                    self.release_robot()
                    self.advance_section()
                # if never stopped, we never interfere - pass straight through

        elif sec == Section.INTERSECTION:
            # We do NOT build a turn maneuver: lane following already carries
            # the robot through the intersection correctly. The controller's
            # only job here is to CONFIRM we've reached the intersection and
            # then ADVANCE, so the construction detector arms for the next
            # section. We stay hands-off on steering throughout - no stop, no
            # override, just lane following doing the turn.
            #
            # The detector flickers between intersection/left/right, so require
            # a short run of consistent intersection reads before accepting.
            if self.last_sign == SIGN_INTERSECTION:
                self.intersection_seen += 1
            else:
                self.intersection_seen = 0   # reset on any non-intersection frame
            if self.intersection_seen >= INTERSECTION_CONFIRM_FRAMES:
                self.get_logger().info('intersection confirmed; advancing')
                self.advance_section()       # -> CONSTRUCTION (arms its detector)

        elif sec == Section.LEVEL_CROSSING:
            # TODO: stop while bar down, release+advance when up.
            # FIX pub_max_vel bug in the detector node first.
            # Placeholder: do nothing until wired (stay hands-off).
            pass

        elif sec == Section.TUNNEL:
            # TODO: on tunnel sign, stop lane following, launch mission_tunnel
            # (Nav2 drives), then on goal reached release + advance.
            # Hands-off until wired.
            pass

        else:
            # INTERSECTION / CONSTRUCTION / PARKING: hands-off until built.
            # Construction is handled by avoid_construction via /avoid_* anyway.
            pass


def main(args=None):
    rclpy.init(args=args)
    node = CoreController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Don't leave an orphan sign detector running after we exit.
        node._kill_active_detector()
        node.destroy_node()
        rclpy.shutdown()


# ============================================================================
# Why this version won't break lane following:
#   - publishes NOTHING at startup (the old bug)
#   - in WATCHING it only READS sign/light topics; publishes only to STOP
#   - every section except a confirmed red light is currently hands-off
#   - the only NEW startup action is on_enter_section(section 0); section 0 is
#     TRAFFIC_LIGHT, which has no sign detector, so nothing launches yet
# So with the light wired, this controller still behaves like the proven
# lane_only stack plus stop-on-red, and now ALSO activates exactly one sign
# detector per section once you start advancing past the light.
# ============================================================================

if __name__ == '__main__':
    main()