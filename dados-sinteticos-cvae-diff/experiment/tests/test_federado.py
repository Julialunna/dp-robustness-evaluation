"""Testes pequenos sem download de pesos ou dados médicos."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from flwr.common import Context, FitRes, EvaluateRes, Status, Code, ndarrays_to_parameters, parameters_to_ndarrays

from federado_dados import load_config, make_partitioner, cached_images
from federado_gerador import prepare_client
from federado_modelo import model, get_weights
from client import FlowerClient
from server import make_server_app


class FederatedTests(unittest.TestCase):
    def test_client_prepares_only_its_partition_and_reuses_cache(self):
        torch.set_num_threads(1)
        cfg = load_config(Path(__file__).resolve().parents[1] / "config_federado.json")
        cfg.update(device="cpu", num_clients=2, partition="iid", classifier_width=4,
                   batch_size=4, local_epochs=1, input_space="images", use_synthetic=True,
                   robustness={"enabled": False})
        images = np.zeros((12, 8, 8, 3), dtype=np.uint8)
        labels = np.array([0, 1, 2] * 4)
        partitioner = make_partitioner(labels, 2, "iid", cfg["alpha"], cfg["seed"])
        indices = np.sort(np.asarray(partitioner.load_partition(1)["index"]))

        def generate(config, cid, local_images, local_labels, folder):
            self.assertEqual(cid, 1)
            np.testing.assert_array_equal(local_labels, labels[indices])
            np.savez(folder / "synthetic.npz", images=local_images, labels=local_labels)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = get_weights(model(3, 9, 4))
            with patch("federado_dados.load_real_split", return_value=(images, labels)), \
                    patch("federado_dados.make_partitioner", return_value=partitioner), \
                    patch.object(partitioner, "load_partition", wraps=partitioner.load_partition) as load_partition, \
                    patch("client.prepare_client", side_effect=generate) as generate_mock:
                FlowerClient(cfg, root, 1, 3, 9).fit(weights, {"server_round": 1})
                generate_mock.assert_called_once()
                load_partition.assert_called_once_with(1)
            self.assertFalse((root / "client_000").exists())
            self.assertTrue((root / "client_001" / "synthetic.npz").exists())
            with patch("client.load_client_partition", side_effect=AssertionError("cache ignorado")), \
                    patch("client.prepare_client", side_effect=AssertionError("gerador repetido")):
                FlowerClient(cfg, root, 1, 3, 9).fit(weights, {"server_round": 2})

    def test_partitions(self):
        labels = np.repeat(np.arange(3), 40)
        for mode in ("iid", "dirichlet"):
            partitioner = make_partitioner(labels, 4, mode, 0.5, 17)
            repeated = make_partitioner(labels, 4, mode, 0.5, 17)
            parts = [np.asarray(partitioner.load_partition(cid)["index"]) for cid in range(4)]
            again = [np.asarray(repeated.load_partition(cid)["index"]) for cid in range(4)]
            np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(labels)))
            for a, b in zip(parts, again):
                np.testing.assert_array_equal(a, b)
                self.assertGreaterEqual(len(a), 2)
        with self.assertRaises(ValueError):
            make_partitioner(labels[:2], 4, "iid", 1, 0)

    def test_generator_cache_and_flower(self):
        torch.set_num_threads(1)
        cfg = load_config(Path(__file__).resolve().parents[1] / "config_federado.json")
        cfg.update(device="cpu", size=8, num_clients=2, rounds=1, batch_size=4, classifier_width=4,
                   local_epochs=1, limit_eval=0, input_space="images", use_synthetic=True,
                   robustness={"enabled": False})
        cfg["generator"]["dp"]["enabled"] = False
        cfg["generator"].update(cvae_epochs=1, diffusion_epochs=1, latent=2, hidden=8,
            width=8, mult=[1, 2], blocks=1, batch=4, warmup=1, steps=2, guidance=1.0, generation_batch=4)
        rng = np.random.default_rng(12)
        images = rng.integers(0, 256, (9, 8, 8, 3), dtype=np.uint8)
        labels = np.array([0] * 5 + [1] * 3 + [2])
        embeddings = rng.normal(size=(9, 4)).astype(np.float32)
        context = Context(run_id=0, node_id=0, node_config={}, state=__import__("flwr").common.RecordDict(), run_config={})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cid in range(2):
                folder = root / f"client_{cid:03d}"
                folder.mkdir()
                with patch("extrator.construir", return_value=object()), patch("extrator.extrair", return_value=embeddings):
                    prepare_client(cfg, cid, images, labels, folder)
                sx, sy = cached_images(root, cid)
                self.assertEqual(sx.shape, images.shape)
                np.testing.assert_array_equal(np.bincount(sy), np.bincount(labels))
                self.assertEqual({path.name for path in folder.iterdir()}, {"synthetic.npz"})
                with patch("client.prepare_client", side_effect=AssertionError("cache não utilizado")):
                    FlowerClient(cfg, root, cid, 3, 9).prepare_data()
                self.assertEqual({path.name for path in folder.iterdir()}, {"synthetic.npz"})
            weights = get_weights(model(3, 9, 4))
            fit_results = []
            for cid in range(2):
                result, n, metrics = FlowerClient(cfg, root, cid, 3, 9).fit(weights, {"server_round": 1})
                self.assertEqual(n, len(labels))
                self.assertTrue(np.isfinite(metrics["train_loss"]))
                self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(weights, result)))
                fit_results.append((None, FitRes(status=Status(code=Code.OK, message=""),
                    parameters=ndarrays_to_parameters(result), num_examples=n, metrics=metrics)))
            # Exercita a avaliação do ServerApp sem iniciar os serviços Ray.
            with patch("server.load_real_split", return_value=(images, labels)):
                app = make_server_app(cfg, root, 3, 9, root)
                components = app._server_fn(context)
                strategy = components.strategy
                strategy.evaluate(0, strategy.initial_parameters)
                parameters, _ = strategy.aggregate_fit(1, fit_results, [])
                strategy.evaluate(1, parameters)
                self.assertFalse((root / "classifier.pt").exists())
                evaluation_results = []
                with patch("client.load_client_partition", return_value=(images, labels)), \
                        patch("client.prepare_client", side_effect=AssertionError("gerador na avaliação")):
                    for cid in range(2):
                        loss, n, metrics = FlowerClient(cfg, root, cid, 3, 9).evaluate(
                            parameters_to_ndarrays(parameters), {})
                        evaluation_results.append((None, EvaluateRes(status=Status(code=Code.OK, message=""),
                            loss=loss, num_examples=n, metrics=metrics)))
                strategy.aggregate_evaluate(1, evaluation_results, [])
            self.assertTrue((root / "classifier.pt").exists())
            records = json.loads((root / "history.json").read_text())
            self.assertNotIn("test_accuracy", records[0])
            self.assertIn("test_accuracy", records[1])
            self.assertIn("train_loss", records[1])
            summary = json.loads((root / "metric.json").read_text())
            self.assertEqual(set(summary), {"test_loss", "test_accuracy",
                                            "test_balanced_accuracy", "test_f1_macro"})
            self.assertEqual(summary, {name: records[1][name] for name in summary})
            self.assertEqual(set(records[1]["client_validation"]), {"client_000", "client_001"})


if __name__ == "__main__":
    unittest.main()
