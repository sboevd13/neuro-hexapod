"""Offline imitation learning for the direct 18-output policy. No simulator state."""

import argparse
from pathlib import Path
import numpy as np
from .geometry import HIP, RADIAL, TANGENTIAL, YAW_SIGN, LINKS, JOINT_LOW, JOINT_HIGH
from .policy import WEIGHTS, features, JointPolicy


def demonstrations(rng, n):
    phase = rng.random(n)
    cmd = rng.uniform(-1, 1, (n, 3))
    cmd[:, :2] /= np.maximum(1, np.linalg.norm(cmd[:, :2], axis=1, keepdims=True))
    k = rng.random(n)
    cmd[k < 0.65] = [1, 0, 0]
    straight = (k >= 0.65) & (k < 0.76)
    cmd[straight, 1:] = 0
    cmd[k > 0.95] = 0
    narrow, low, ground = rng.random((3, n))
    kind = rng.integers(0, 10, n)
    narrow[kind < 4] = 0
    low[(kind < 2) | (kind >= 8)] = 0
    ground[kind != 0] = 0
    offset = rng.uniform(-0.04, 0.04, n) * (narrow > 0)
    error = rng.uniform(-0.25, 0.25, n)
    rate = rng.uniform(-2, 2, n)
    fine = rng.random(n) < 0.75
    offset[fine] *= 0.4
    error[fine] *= 0.15
    rate[fine] *= 0.17
    x = features(
        phase,
        cmd,
        0.56 - 0.14 * narrow,
        0.19 - 0.05 * low,
        offset,
        error,
        rate,
        0.04 * ground,
    )
    # A feedback expert generates labels only. The deployed network learns both
    # the step cycle and the joint response to passage dimensions and drift.
    moving = np.minimum(1.0, np.linalg.norm(cmd, axis=1) * 5)
    cmd[:, 1] += moving * (
        np.clip(10 * offset, -0.32, 0.32)
        - np.clip(4 * error * cmd[:, 0], -0.25, 0.25) * narrow
    )
    cmd[:, 2] = np.clip(cmd[:, 2] - moving * (2.4 * error + 0.18 * rate), -1, 1)
    narrow, low, ground = (v[:, None] for v in (narrow, low, ground))
    p = (phase[:, None] + np.arange(6) * 0.5) % 1
    swing = np.clip((p - 0.63) / 0.37, 0, 1)
    sweep = np.where(p < 0.63, 0.5 - p / 0.63, -0.5 + swing**2 * (3 - 2 * swing))
    tuck = np.deg2rad([21, 41, -21, -21, -41, 21]) * narrow
    middle = np.array([0, 1, 0, 0, 1, 0])
    radius = 0.116 - 0.017 * narrow + low * (0.039 - 0.014 * narrow * middle)
    height = 0.112 - 0.019 * narrow - low * (0.055 - 0.013 * narrow)
    lift = 0.031 - 0.010 * narrow - low * (0.018 - 0.007 * narrow) + 0.036 * ground
    neutral = radius[:, :, None] * (
        RADIAL * np.cos(tuck[:, :, None]) - TANGENTIAL * np.sin(tuck[:, :, None])
    )
    tangent = (HIP + neutral)[:, :, ::-1] * [-1, 1] / 0.21
    velocity = cmd[:, None, :2] + cmd[:, None, 2:] * tangent
    stride = 0.075 * (1 - 0.37 * narrow - 0.20 * low) * (1 - 0.57 * narrow * middle)
    xy = neutral + (stride * sweep)[:, :, None] * velocity
    z = (
        -height
        + np.minimum(1, np.linalg.norm(velocity, axis=2))
        * lift
        * np.sin(np.pi * swing) ** 1.35
    )
    a, b, c = LINKS
    length = np.linalg.norm(xy, axis=2) - a
    dist = np.clip(np.hypot(length, z), abs(b - c) + 0.001, b + c - 0.001)
    yaw = YAW_SIGN * np.arctan2((xy * TANGENTIAL).sum(2), (xy * RADIAL).sum(2))
    hip = np.arctan2(z, length) + np.arccos((b * b + dist**2 - c * c) / (2 * b * dist))
    knee = -np.arccos((dist**2 - b * b - c * c) / (2 * b * c))
    y = np.stack([yaw, hip, knee], axis=2).reshape(n, 18)
    return x, np.clip(y, JOINT_LOW, JOINT_HIGH).astype(np.float32)


def train(output, epochs, seed):
    from sklearn.neural_network import MLPRegressor

    rng = np.random.default_rng(seed)
    x, y = demonstrations(rng, 65536)
    xt, yt = demonstrations(rng, 8192)
    mean = y.mean(0)
    net = MLPRegressor(
        hidden_layer_sizes=(96, 96),
        activation="tanh",
        batch_size=512,
        learning_rate_init=0.003,
        random_state=seed,
    )
    for step in range(epochs):
        if step in (int(0.65 * epochs), int(0.88 * epochs)):
            net.learning_rate_init /= 4
            # Preserve the fitted weights while starting a new Adam schedule.
            net.set_params(warm_start=True, max_iter=1)
            import warnings
            from sklearn.exceptions import ConvergenceWarning

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                net.fit(x, y - mean)
        else:
            net.partial_fit(x, y - mean)
        if (step + 1) % 20 == 0 or step + 1 == epochs:
            data = {}
            for i, (w, b) in enumerate(zip(net.coefs_, net.intercepts_)):
                data[f"w{i}"] = w
                data[f"b{i}"] = b + mean if i == 2 else b
            np.savez_compressed(output, **data)
            diff = np.rad2deg(abs(JointPolicy(output)(xt) - yt))
            print(
                f"epoch {step+1}: validation MAE {diff.mean():.3f}°, p95 {np.percentile(diff,95):.3f}°",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=WEIGHTS)
    p.add_argument("--epochs", type=int, default=180)
    p.add_argument("--seed", type=int, default=2703)
    args = p.parse_args()
    train(args.output, args.epochs, args.seed)
