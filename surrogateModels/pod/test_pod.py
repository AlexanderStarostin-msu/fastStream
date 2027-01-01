"""
USAGE
  python -m unittest surrogateModels.pod.test_pod

REQUIREMENTS
  Exercise the POD model classes on deterministic small velocity snapshots,
  including safe NPZ persistence and the calm-case output invariant.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from surrogateModels.pod.pod import PodGpr, PodRbf


class PodModelTests(unittest.TestCase):
    def setUp(self):
        self.betas = np.asarray([0, 90, 180, 270], dtype=float)
        self.speeds = np.asarray([2, 4, 6, 8], dtype=float)
        phase = np.deg2rad(self.betas)
        rows = []
        for beta, speed in zip(phase, self.speeds):
            cells = np.arange(12, dtype=float)
            rows.append(np.column_stack((speed * np.cos(beta) + cells * 0.01,
                                         speed * np.sin(beta) - cells * 0.02,
                                         speed * 0.1 + cells * 0.03)).reshape(-1))
        self.snapshots = np.asarray(rows)

    def test_models_round_trip_and_predict_zero_for_calm_case(self):
        models = (
            PodRbf(r_modes=2, smoothing=1e-8).fit(self.betas, self.speeds, self.snapshots),
            PodGpr(
                r_modes=2,
                bearing_length_scale=0.5,
                speed_length_scale=2.0,
                optimize=False,
            ).fit(self.betas, self.speeds, self.snapshots),
        )
        np.testing.assert_array_equal(models[1].initial_length_scale, np.asarray([0.5, 2.0]))
        np.testing.assert_array_equal(models[1].length_scale_, np.asarray([0.5, 2.0]))
        with tempfile.TemporaryDirectory() as directory:
            for model in models:
                path = Path(directory) / f"{model.kind}.npz"
                model.save(path)
                loaded = type(model).load(path, expected_dof=self.snapshots.shape[1])
                np.testing.assert_allclose(
                    loaded.predict(np.asarray([45.0]), np.asarray([5.0])),
                    model.predict(np.asarray([45.0]), np.asarray([5.0])),
                    rtol=1e-10,
                    atol=1e-10,
                )
                np.testing.assert_array_equal(
                    loaded.predict(np.asarray([0.0]), np.asarray([0.0])),
                    np.zeros((1, self.snapshots.shape[1])),
                )


if __name__ == "__main__":
    unittest.main()