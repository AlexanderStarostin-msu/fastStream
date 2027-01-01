"""
USAGE
  python -m unittest surrogateModels.nn.test_nn

REQUIREMENTS
  Exercise Fourier-MLP fitting, checkpoint persistence, batched prediction,
  and writing a distinct OpenFOAM vector field on a small deterministic dataset.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from surrogateModels.config import load_json_config
from surrogateModels.nn.mlp_raw import MlpRaw
from surrogateModels.nn.mlp_with_fourier import (
    load_model,
    predict_field,
    read_openfoam_u_internal,
    load_training_history,
    save_model,
    save_training_history,
    training_history_path,
    train_model,
    write_openfoam_field,
)


class NeuralNetworkTests(unittest.TestCase):
    def test_json_config_cli_precedence_and_missing_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "settings.cfg"
            path.write_text('{"training": {"epochs": 20}, "output": {"origin": [0, 0, 20]}}')
            config, _ = load_json_config(
                path,
                ("training.epochs", "output.origin", "paths.target"),
                ("training.epochs=250", "paths.target=case"),
            )
            self.assertEqual(config.getint("training", "epochs"), 250)
            self.assertEqual(config.get("output", "origin"), "[0, 0, 20]")
            self.assertEqual(config.get("paths", "target"), "case")

            with self.assertRaisesRegex(ValueError, "missing required settings: paths.target"):
                load_json_config(path, ("training.epochs", "output.origin", "paths.target"))

    def test_fit_reload_prediction_and_openfoam_field(self):
        torch.set_num_threads(1)
        coordinates = np.asarray(
            [[x, y, z] for x in (0.0, 1.0, 2.0) for y, z in ((0.0, 1.0), (1.0, 0.0))],
            dtype=np.float32,
        )
        betas = np.asarray([0.0, 90.0, 180.0, 270.0], dtype=np.float32)
        speeds = np.asarray([2.0, 4.0, 3.0, 5.0], dtype=np.float32)
        snapshots = []
        for beta, speed in zip(np.deg2rad(betas), speeds):
            snapshots.append(
                np.column_stack(
                    (
                        speed * np.cos(beta) + coordinates[:, 0] * 0.1,
                        speed * np.sin(beta) + coordinates[:, 1] * 0.2,
                        speed * 0.05 + coordinates[:, 2] * 0.3,
                    )
                )
            )
        snapshots = np.asarray(snapshots)
        model_settings = {
            "fourier_dim": 4,
            "hidden_dim": 16,
            "fourier_scale": 1.0,
            "seed": 2,
        }
        training_settings = {
            "epochs": 2,
            "batch_size": 8,
            "steps_per_epoch": 2,
            "learning_rate": 0.002,
            "weight_decay": 0.0,
            "validation_samples": 8,
            "seed": 2,
        }
        model, checkpoint, history = train_model(
            coordinates,
            betas,
            speeds,
            snapshots.reshape(len(betas), -1),
            model_settings,
            training_settings,
            torch.device("cpu"),
        )
        self.assertEqual(len(history), 2)
        self.assertEqual(checkpoint["model"]["kind"], "with_fourier")
        self.assertEqual(model.network[0].in_features, 4 * 2 + 3)
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "fourier_mlp.pt"
            save_model(model_path, model, checkpoint)
            history_path = training_history_path(model_path)
            save_training_history(history_path, history)
            self.assertEqual(history_path.parent, model_path.parent)
            self.assertEqual(load_training_history(history_path, checkpoint), history)
            legacy_path = Path(temporary) / "legacy_mlp.pt"
            legacy_checkpoint = {
                key: value
                for key, value in checkpoint.items()
                if key not in {"optimizer_state", "numpy_rng_state", "history", "completed_epochs"}
            }
            legacy_checkpoint["version"] = 2
            save_model(legacy_path, model, legacy_checkpoint)
            _, loaded_legacy_checkpoint = load_model(legacy_path, torch.device("cpu"))
            self.assertEqual(loaded_legacy_checkpoint["version"], 2)
            loaded_model, loaded_checkpoint = load_model(model_path, torch.device("cpu"))
            resumed_model, resumed_checkpoint, resumed_history = train_model(
                coordinates,
                betas,
                speeds,
                snapshots.reshape(len(betas), -1),
                model_settings,
                {**training_settings, "epochs": 1},
                torch.device("cpu"),
                (loaded_model, loaded_checkpoint),
            )
            self.assertEqual([row["epoch"] for row in resumed_history], [1.0, 2.0, 3.0])
            self.assertIn("optimizer_state", resumed_checkpoint)
            save_model(model_path, resumed_model, resumed_checkpoint)
            save_training_history(history_path, resumed_history)
            self.assertEqual(load_training_history(history_path, resumed_checkpoint), resumed_history)
            prediction = predict_field(
                resumed_model,
                resumed_checkpoint,
                coordinates,
                45.0,
                3.0,
                batch_size=4,
                device=torch.device("cpu"),
            )
            self.assertEqual(prediction.shape, (len(coordinates), 3))
            self.assertTrue(np.all(np.isfinite(prediction)))
            for beta in (0.0, 123.4, 359.9):
                calm_prediction = predict_field(
                    loaded_model,
                    loaded_checkpoint,
                    coordinates,
                    beta,
                    0.0,
                    batch_size=4,
                    device=torch.device("cpu"),
                )
                np.testing.assert_array_equal(calm_prediction, np.zeros_like(calm_prediction))

            source = Path(temporary) / "U"
            source.write_text(
                'FoamFile { object U; }\n'
                'dimensions [0 1 -1 0 0 0 0];\n'
                'internalField nonuniform List<vector> 6 ((0 0 0) (0 0 0) '
                '(0 0 0) (0 0 0) (0 0 0) (0 0 0));\n'
                'boundaryField { inlet { type fixedValue; value uniform (1 0 0); } }\n'
            )
            output = Path(temporary) / "U_FourierMLP"
            write_openfoam_field(source, output, "U_FourierMLP", prediction)
            np.testing.assert_allclose(read_openfoam_u_internal(output), prediction)
            self.assertIn("object U_FourierMLP;", output.read_text())
            self.assertIn("boundaryField", output.read_text())

    def test_raw_coordinate_mlp_has_no_fourier_layer(self):
        model = MlpRaw(hidden_dim=16, seed=2)
        coordinates = np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32)
        parameters = np.asarray([[0.5, 0.8660254, 0.25]], dtype=np.float32)
        features = model.make_numpy_features(coordinates, parameters)
        self.assertEqual(features.shape, (1, 6))
        np.testing.assert_array_equal(features[0, :3], coordinates[0])
        np.testing.assert_array_equal(features[0, 3:], parameters[0])
        self.assertEqual(model.network[0].in_features, 6)


if __name__ == "__main__":
    unittest.main()
