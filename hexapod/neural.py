"""Closed-loop neural control from operator command, IMU and camera only."""

import numpy as np
from .gait import initial_pose, wrap_angle
from .geometry import JOINT_LOW, JOINT_HIGH, SERVO_SPEED, LINKS
from .policy import JointPolicy, features
from .ports import Targets


class NeuralController:
    def __init__(self, policy=None, *, blind=False):
        self.policy = policy if policy is not None else JointPolicy()
        self.blind = blind
        self.command = np.zeros(3)
        self.phase = 0.0
        self.heading = None
        self.width, self.roof = 0.56, 0.19
        self.offset = self.terrain = 0.0
        self.seen = np.zeros(3)
        self.last_scan = None
        self.angles = initial_pose(LINKS)

    @property
    def compact(self):
        return float(np.clip((0.56 - self.width) / 0.14, 0.0, 1.0))

    def predict(self, error, yaw_rate):
        width, roof, offset, terrain = (
            self.width,
            self.roof,
            self.offset,
            self.terrain,
        )
        if self.blind:
            width, roof, offset, terrain = 0.56, 0.19, 0.0, 0.0
        x = features(
            self.phase, self.command, width, roof, offset, error, yaw_rate, terrain
        )
        # Average with the sagittal reflection, exchanging the two tripods.
        mirror = x.copy()
        mirror[[0, 2, 4, 6, 9, 10, 14, 15, 16]] *= -1
        a, b = self.policy(np.stack([x, mirror]))
        return (a + np.roll(b, 9)) * 0.5

    def update_scan(self, scan, dt):
        # Retain clearances after the front camera loses sight of the exit.
        self.seen = np.maximum(0.0, self.seen - dt * np.linalg.norm(self.command[:2]))
        if scan.time != self.last_scan:
            self.last_scan = scan.time
            if scan.left_m is not None and scan.right_m is not None:
                width = scan.left_m + scan.right_m
                if width < 0.56:
                    self.width = min(self.width, width)
                    self.seen[0] = 6.8
                    self.offset += 0.45 * (
                        (scan.left_m - scan.right_m) / 2 - self.offset
                    )
            else:
                self.offset *= 0.65
            if scan.roof_m is not None and scan.roof_m < 0.19:
                self.roof = min(self.roof, scan.roof_m)
                self.seen[1] = 6.8
            if (
                scan.roof_m is None
                and not (scan.left_m and scan.right_m)
                and max(scan.ground_m) > 0.009
            ):
                self.terrain = max(self.terrain, max(scan.ground_m))
                self.seen[2] = 4.0
        if not self.seen[0]:
            self.width = min(0.56, self.width + 0.18 * dt)
            self.offset = 0.0
        if not self.seen[1]:
            self.roof = min(0.19, self.roof + 0.07 * dt)
        if not self.seen[2]:
            self.terrain = max(0.0, self.terrain - 0.06 * dt)

    def step(self, command, sensors, dt):
        if not 0 < dt <= 0.1:
            raise ValueError("Invalid control interval")
        desired = command.vector()
        scan = sensors.scan
        fresh = scan.valid and -0.001 <= sensors.time - scan.time <= 0.35
        imu_ok = np.isfinite([sensors.rpy, sensors.gyro]).all()
        forward = desired[0] > 0.03
        blocked = forward and (
            (scan.wall_m is not None and scan.wall_m < 0.4)
            or (scan.roof_m is not None and scan.roof_m < 0.138)
            or (
                scan.left_m is not None
                and scan.right_m is not None
                and scan.left_m + scan.right_m < 0.405
            )
        )
        if not imu_ok or (forward and not fresh) or blocked:
            self.command.fill(0.0)
            self.heading = None
            return Targets(
                self.angles.copy(), "blocked" if fresh and imu_ok else "sensor_stop"
            )
        if self.heading is None:
            self.heading = sensors.rpy[2]
        self.command += np.clip(desired - self.command, -3 * dt, 3 * dt)
        if fresh and forward:
            self.update_scan(scan, dt)
        self.heading = wrap_angle(self.heading + self.command[2] * 0.44 * dt)
        error = wrap_angle(sensors.rpy[2] - self.heading)
        moving = np.linalg.norm(self.command) > 0.001
        if not moving:
            self.heading = sensors.rpy[2]
        target = self.predict(
            error if moving else 0.0, sensors.gyro[2] if moving else 0.0
        )
        target = np.clip(target, JOINT_LOW, JOINT_HIGH)
        self.angles += np.clip(
            target - self.angles, -SERVO_SPEED * dt, SERVO_SPEED * dt
        )
        if moving:
            self.phase = (self.phase + dt / 0.69) % 1.0
        low, narrow = self.roof < 0.189, self.width < 0.555
        if low and narrow:
            mode = "combined"
        elif low:
            mode = "low"
        elif narrow:
            mode = "narrow"
        else:
            mode = "rough" if self.terrain else "normal"
        return Targets(self.angles.copy(), mode)
