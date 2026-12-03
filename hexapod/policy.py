"""Direct absolute joint-angle policy. Inference only needs NumPy."""

from pathlib import Path
import numpy as np

WEIGHTS = Path(__file__).with_name("weights") / "direct.npz"


def features(phase, command, width, roof, offset, heading, yaw_rate, terrain):
    """Shared feature order for scalar control and batch training (metres, radians)."""
    theta = np.asarray(phase)[..., None] * (2 * np.pi * np.arange(1, 5))
    context = np.stack(
        (
            np.linalg.norm(command, axis=-1),
            np.clip((0.56 - width) / 0.14, 0.0, 1.0),
            np.clip((0.19 - roof) / 0.05, 0.0, 1.0),
            np.clip(offset / 0.04, -1.0, 1.0),
            np.clip(heading / 0.25, -1.0, 1.0),
            np.clip(yaw_rate / 2.0, -1.0, 1.0),
            np.clip(terrain / 0.04, 0.0, 1.0),
        ),
        axis=-1,
    )
    return np.concatenate(
        (np.sin(theta), np.cos(theta), command, context), axis=-1
    ).astype(np.float32)


class JointPolicy:
    def __init__(self, path=WEIGHTS):
        with np.load(path, allow_pickle=False) as weights:
            self.layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(3)]

    def __call__(self, x):
        for w, b in self.layers[:-1]:
            x = np.tanh(x @ w + b)
        w, b = self.layers[-1]
        return x @ w + b
