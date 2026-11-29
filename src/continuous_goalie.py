"""Continuous stepper tracker for the Pi (replaces the stop-start Goalie.move_to for vision tracking).

A background thread keeps a short queue of small pulse batches (~5 ms each) filled at all times.
Every batch the planner picks the fastest safe pulse frequency toward the *latest* target, limited by
peak speed, acceleration, and braking distance. The target can change at any moment; the motor only
stops when it is at the target, or when the direction has to reverse (it brakes through zero first).
"""
import math
import threading
import time

from moveGoalieTest import (Goalie, PULSE_GPIO, DIR_GPIO, START_HZ, ACCEL_HZ_PER_SEC,
                            min_position, max_position, target_steps, PULSES_PER_REV, center_position)

BATCH_S = .005   # nominal duration of one pulse batch
LEAD_S = .015    # keep about this much pulse time queued ahead of the motor


class MotionPlanner:
    """Hardware-free planner: call plan() once per batch. Unit-testable without a Pi."""
    def __init__(self, peak_hz, start_hz=START_HZ, accel=ACCEL_HZ_PER_SEC, batch_s=BATCH_S):
        self.peak, self.start, self.accel, self.bs = peak_hz, start_hz, accel, batch_s
        self.speed = 0.
        self.direction = 0
        self.dt = batch_s   # real duration of the previous batch

    def stop_distance(self):
        """Steps needed to brake from the current speed."""
        if not self.direction:
            return 0
        return int(math.ceil(max(0., self.speed**2 - self.start**2) / (2*self.accel))) + 1

    def plan(self, committed, target):
        """Return (direction, pulses, frequency_hz), or None when stopped/idle."""
        dist = target - committed
        sign = (dist > 0) - (dist < 0)
        if self.direction == 0:
            if sign == 0:
                return None
            self.direction, self.speed = sign, self.start
        elif sign != self.direction:
            # At the target, or the target is behind us: brake, then stop (a reversal starts next call).
            self.speed -= self.accel*self.dt
            if self.speed <= self.start:
                self.speed, self.direction = 0., 0
                return None
        else:
            # Fastest speed we can still brake from, leaving one batch of margin so we don't overshoot.
            room = max(0., abs(dist) - self.speed*self.bs)
            allowed = math.sqrt(self.start**2 + 2*self.accel*room)
            wanted = min(self.speed + self.accel*self.dt, allowed, self.peak)
            self.speed = max(wanted, self.speed - self.accel*self.dt, self.start)
        pulses = max(1, int(round(self.speed*self.bs)))
        if sign == self.direction:
            pulses = min(pulses, abs(dist))
        self.dt = pulses/self.speed
        return self.direction, pulses, self.speed


class ContinuousGoalie(Goalie):
    def __init__(self, peak_rpm, chip=None, dry_run=False, accel=ACCEL_HZ_PER_SEC):
        super().__init__(peak_rpm, chip, dry_run)
        self.planner = MotionPlanner(self.peak_hz, accel=accel)
        self.fault = None
        self._target = 0
        self._lock = threading.Lock()
        self._quit = threading.Event()
        self._thread = None

    # current_steps counts pulses already queued, so it runs a few ms ahead of the shaft.
    @property
    def angle(self):
        return center_position + self.current_steps*360./PULSES_PER_REV

    @property
    def speed_rpm(self):
        return self.planner.direction*self.planner.speed*60./PULSES_PER_REV

    def start(self):
        if not self.position_known:
            raise RuntimeError('paddle may not be centered. Recenter physically before restarting')
        self._target = self.current_steps
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_target_angle(self, angle):
        if not math.isfinite(angle):
            return
        angle = max(min_position, min(max_position, angle))
        with self._lock:
            self._target = target_steps(angle)

    def hold(self):
        """Brake smoothly and stay where we stop."""
        with self._lock:
            self._target = self.current_steps + self.planner.direction*self.planner.stop_distance()

    def _run(self):
        pin_dir = None
        busy_until = 0.
        try:
            while not self._quit.is_set():
                now = time.monotonic()
                if busy_until - now > LEAD_S:
                    time.sleep(.001)
                    continue
                with self._lock:
                    target = self._target
                step = self.planner.plan(self.current_steps, target)
                if step is None:
                    time.sleep(.001)
                    continue
                direction, pulses, freq = step
                if direction != pin_dir:
                    while time.monotonic() < busy_until:   # queue must be empty before DIR changes
                        time.sleep(.0005)
                    if self.lgpio:
                        self.lgpio.gpio_write(self.handle, DIR_GPIO, 0 if direction > 0 else 1)
                    time.sleep(.003)                       # driver direction setup time
                    pin_dir = direction
                    busy_until = time.monotonic()
                if self.lgpio:
                    rc = self.lgpio.tx_pwm(self.handle, PULSE_GPIO, freq, 50.0, 0, pulses)
                    if rc is not None and rc < 0:
                        raise RuntimeError(f'tx_pwm failed ({rc})')
                self.current_steps += direction*pulses
                busy_until = max(busy_until, now) + pulses/freq
        except BaseException as err:
            self.fault = err
            self.position_known = False
            self.stop()

    def close(self):
        self._quit.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        super().close()
