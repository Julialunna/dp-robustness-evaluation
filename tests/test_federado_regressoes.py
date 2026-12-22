"""Regressões de dados locais, interrupções de escrita e falhas federadas."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from flwr.common import Context, RecordDict, FitRes, EvaluateRes, Status, Code, parameters_to_ndarrays
from flwr.server import Server
from flwr.server.client_manager import SimpleClientManager

from artefatos import atomic_write, atomic_json
from federado_dados import (load_config, experiment_dir, load_real_split,
                            load_client_partition, make_partitioner)
from server import make_server_app
from federado_modelo import evaluate, model, get_weights
from client import FlowerClient


class RegressionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.cfg = load_config(Path(__file__).resolve().parents[1] / "config_federado.json")
        self.cfg.update(data=str(self.folder), output=str(self.folder / "output"), auto_download=False,
                        device="cpu", size=8, num_clients=2, partition="iid", rounds=1,
                        classifier_width=4, batch_size=4, input_space="images",
                        robustness={"enabled": False})
        rng = np.random.default_rng(31)
        self.images = rng.integers(0, 256, (20, 8, 8, 3), dtype=np.uint8)
        self.labels = np.array([0, 1] * 10)
        self.source = self.folder / "pathmnist_8.npz"
        np.savez_compressed(self.source, **{key: value for split in ("train", "val", "test")
            for key, value in ((f"{split}_images", self.images), (f"{split}_labels", self.labels[:, None]))})

    def test_real_npz_partitions_and_limits(self):
        for mode in ("iid", "dirichlet"):
            for limit in (0, 12):
                self.cfg.update(partition=mode, limit_train=limit)
                chosen = (np.sort(np.random.default_rng(self.cfg["seed"]).choice(20, limit, replace=False))
                          if limit else np.arange(20))
                partitioner = make_partitioner(self.labels[chosen], 2, mode,
                                               self.cfg["alpha"], self.cfg["seed"])
                collected = []
                for cid in range(2):
                    expected = chosen[np.sort(np.asarray(partitioner.load_partition(cid)["index"]))]
                    local_images, local_labels = load_client_partition(self.cfg, cid)
                    np.testing.assert_array_equal(local_images, self.images[expected])
                    np.testing.assert_array_equal(local_labels, self.labels[expected])
                    collected.extend(expected)
                np.testing.assert_array_equal(np.sort(collected), chosen)
        limited_images, limited_labels = load_real_split(self.cfg, "val", 3)
        expected = np.sort(np.random.default_rng(self.cfg["seed"]).choice(20, 3, replace=False))
        np.testing.assert_array_equal(limited_images, self.images[expected])
        np.testing.assert_array_equal(limited_labels, self.labels[expected])
        root = experiment_dir(self.cfg)
        self.assertEqual(list(root.iterdir()), [])

    def test_224_images_load_directly_from_npz(self):
        images = np.zeros((8, 224, 224, 3), dtype=np.uint8)
        images[7] = 127
        path = self.folder / "pathmnist_224.npz"
        np.savez_compressed(path, train_images=images, train_labels=np.arange(8)[:, None])
        self.cfg["size"] = 224
        loaded, labels = load_real_split(self.cfg, "train", 3)
        expected = np.sort(np.random.default_rng(self.cfg["seed"]).choice(8, 3, replace=False))
        self.assertEqual(loaded.shape, (3, 224, 224, 3))
        np.testing.assert_array_equal(loaded, images[expected])
        np.testing.assert_array_equal(labels, expected)

    def test_interrupted_writes_preserve_outputs_and_publish_no_partial_file(self):
        def fail_after_partial_write(fh):
            fh.write(b"incompleto")
            raise OSError("interrupção simulada")

        fresh = self.folder / "synthetic.npz"
        with self.assertRaises(OSError):
            atomic_write(fresh, fail_after_partial_write)
        self.assertFalse(fresh.exists())

        checkpoint = self.folder / "classifier.pt"
        weights = {"weights": torch.ones(2)}
        atomic_write(checkpoint, lambda fh: torch.save(weights, fh))
        original = checkpoint.read_bytes()
        with patch("torch.save", side_effect=lambda obj, fh: fail_after_partial_write(fh)):
            with self.assertRaises(OSError):
                atomic_write(checkpoint, lambda fh: torch.save(weights, fh))
        self.assertEqual(checkpoint.read_bytes(), original)
        torch.load(checkpoint, map_location="cpu", weights_only=False)

        metrics = self.folder / "history.json"
        atomic_json(metrics, [{"round": 0}])
        with patch("artefatos.os.replace", side_effect=OSError("interrupção simulada")):
            with self.assertRaises(OSError):
                atomic_json(metrics, [{"round": 1}])
        self.assertEqual(json.loads(metrics.read_text()), [{"round": 0}])
        self.assertEqual(list(self.folder.glob("*.tmp")), [])

    def make_strategy(self):
        root = experiment_dir(self.cfg)
        run = root / "run"
        run.mkdir()
        context = Context(run_id=0, node_id=0, node_config={}, state=RecordDict(), run_config={})
        return make_server_app(self.cfg, root, 3, 9, run)._server_fn(context).strategy, run

    def result(self, parameters, n, loss):
        return (None, FitRes(status=Status(code=Code.OK, message=""), parameters=parameters,
                             num_examples=n, metrics={"train_loss": loss}))

    def test_failed_round_aborts_server_and_does_not_save_classifier(self):
        strategy, run = self.make_strategy()
        results = [self.result(strategy.initial_parameters, 4, 1.0)]
        failures = [RuntimeError("cliente falhou")]
        server = Server(client_manager=SimpleClientManager(), strategy=strategy)

        def round_fit(**kwargs):
            return strategy.aggregate_fit(1, results, failures)

        with patch.object(server, "fit_round", side_effect=round_fit):
            with self.assertRaisesRegex(RuntimeError, "Rodada 1 rejeitada"):
                server.fit(num_rounds=1, timeout=None)
        records = json.loads((run / "history.json").read_text())
        self.assertEqual(records[-1]["status"], "failed")
        self.assertEqual(records[-1]["fit_failures"], 1)
        self.assertFalse((run / "metric.json").exists())
        self.assertFalse((run / "classifier.pt").exists())
        with self.assertRaisesRegex(RuntimeError, "agregação bem-sucedida"):
            strategy.evaluate(1, results[0][1].parameters)

    def test_successful_round_persists_weighted_train_loss_and_real_evaluation(self):
        strategy, run = self.make_strategy()
        results = [self.result(strategy.initial_parameters, 4, 2.0),
                   self.result(strategy.initial_parameters, 2, 5.0)]
        server = Server(client_manager=SimpleClientManager(), strategy=strategy)

        def round_fit(**kwargs):
            parameters, metrics = strategy.aggregate_fit(1, results, [])
            return parameters, metrics, (results, [])

        def round_evaluate(**kwargs):
            local_results = []
            for cid in range(self.cfg["num_clients"]):
                loss, n, metrics = FlowerClient(self.cfg, run.parent, cid, 3, 9).evaluate(
                    parameters_to_ndarrays(server.parameters), {})
                local_results.append((None, EvaluateRes(status=Status(code=Code.OK, message=""),
                    loss=loss, num_examples=n, metrics=metrics)))
            loss, metrics = strategy.aggregate_evaluate(1, local_results, [])
            return loss, metrics, (local_results, [])

        with patch.object(server, "fit_round", side_effect=round_fit), \
                patch.object(server, "evaluate_round", side_effect=round_evaluate):
            server.fit(num_rounds=1, timeout=None)
        records = json.loads((run / "history.json").read_text())
        self.assertNotIn("test_accuracy", records[0])
        self.assertEqual(records[1]["train_loss"], 3.0)
        self.assertEqual(records[1]["fit_clients"], 2)
        self.assertEqual(records[1]["status"], "completed")
        self.assertIn("test_accuracy", records[1])
        summary = json.loads((run / "metric.json").read_text())
        self.assertEqual(set(summary), {"test_loss", "test_accuracy",
                                        "test_balanced_accuracy", "test_f1_macro"})
        self.assertEqual(summary, {name: records[1][name] for name in summary})
        self.assertTrue((run / "classifier.pt").exists())
        self.assertEqual(set(records[1]["client_validation"]), {"client_000", "client_001"})
        self.assertEqual(sum(v["num_examples"] for v in records[1]["client_validation"].values()), 20)
        for local in records[1]["client_validation"].values():
            self.assertEqual(set(local), {"num_examples", "loss", "accuracy", "balanced_accuracy", "f1_macro"})
        for name in ("accuracy", "balanced_accuracy", "f1_macro"):
            self.assertIn(f"val_{name}", records[0])
            self.assertNotIn(f"test_{name}", records[0])
            self.assertIn(f"val_{name}", records[1])
            self.assertIn(f"test_{name}", records[1])

    def test_validation_partitions_are_fixed_disjoint_and_use_official_val(self):
        # O treino tem valores diferentes para detectar um split escolhido incorretamente.
        validation_images = self.images.copy()
        train_images = np.zeros_like(self.images)
        np.savez_compressed(self.source, train_images=train_images, train_labels=self.labels[:, None],
            val_images=validation_images, val_labels=self.labels[:, None],
            test_images=self.images, test_labels=self.labels[:, None])
        for mode in ("iid", "dirichlet"):
            for limit in (0, 12):
                self.cfg.update(partition=mode, limit_eval=limit)
                selected = (np.sort(np.random.default_rng(self.cfg["seed"]).choice(20, limit, replace=False))
                            if limit else np.arange(20))
                partitioner = make_partitioner(self.labels[selected], 2, mode,
                                               self.cfg["alpha"], self.cfg["seed"], minimum=1)
                collected = []
                for cid in range(2):
                    idx = selected[np.sort(np.asarray(partitioner.load_partition(cid)["index"]))]
                    images, labels = load_client_partition(self.cfg, cid, split="val")
                    again, again_labels = load_client_partition(self.cfg, cid, split="val")
                    np.testing.assert_array_equal(images, validation_images[idx])
                    np.testing.assert_array_equal(labels, self.labels[idx])
                    np.testing.assert_array_equal(images, again)
                    np.testing.assert_array_equal(labels, again_labels)
                    collected.extend(idx)
                np.testing.assert_array_equal(np.sort(collected), selected)

    def test_client_evaluation_uses_incoming_global_weights_without_generating_images(self):
        root = self.folder / "unused_cache"
        client = FlowerClient(self.cfg, root, 1, 3, 9)
        net = model(3, 9, self.cfg["classifier_width"])
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
        _, labels = load_client_partition(self.cfg, 1, split="val")
        with patch("client.prepare_client", side_effect=AssertionError("gerador na avaliação")):
            for predicted_class in (0, 1):
                with torch.no_grad():
                    net[-1].bias.zero_()
                    net[-1].bias[predicted_class] = 2
                loss, n, metrics = client.evaluate(get_weights(net), {})
                self.assertEqual(n, len(labels))
                self.assertEqual(metrics["client_id"], 1)
                self.assertAlmostEqual(metrics["accuracy"], float(np.mean(labels == predicted_class)))
                self.assertTrue(np.isfinite(loss))
        self.assertFalse(root.exists())

    def test_failed_local_evaluation_prevents_final_checkpoint(self):
        strategy, run = self.make_strategy()
        results = [self.result(strategy.initial_parameters, 4, 1.0)]
        parameters, _ = strategy.aggregate_fit(1, results, [])
        strategy.evaluate(1, parameters)
        self.assertFalse((run / "classifier.pt").exists())
        with self.assertRaisesRegex(RuntimeError, "Avaliação da rodada 1 rejeitada"):
            strategy.aggregate_evaluate(1, [], [RuntimeError("avaliação local falhou")])
        records = json.loads((run / "history.json").read_text())
        self.assertEqual(records[-1]["status"], "failed")
        self.assertEqual(records[-1]["evaluation_failures"], 1)
        self.assertFalse((run / "metric.json").exists())
        self.assertFalse((run / "classifier.pt").exists())


class ClassificationMetricTests(unittest.TestCase):
    def test_metrics_use_full_dataset_and_are_independent_of_batch_size(self):
        labels = torch.tensor([0] * 5 + [1] * 3 + [2] * 2)
        predictions = torch.tensor([0, 0, 0, 1, 1, 0, 1, 1, 1, 2])
        logits = torch.full((10, 3), -2.0)
        logits[torch.arange(10), predictions] = 2.0
        dataset = torch.utils.data.TensorDataset(logits, labels)
        for batch in (3, 7, 10):
            with self.subTest(batch_size=batch):
                loss, metrics = evaluate(torch.nn.Identity(),
                    torch.utils.data.DataLoader(dataset, batch_size=batch), "cpu")
                self.assertAlmostEqual(loss, torch.nn.functional.cross_entropy(logits, labels).item(), places=6)
                self.assertAlmostEqual(metrics["accuracy"], 0.6)
                self.assertAlmostEqual(metrics["balanced_accuracy"], (3 / 5 + 2 / 3 + 1 / 2) / 3)
                self.assertAlmostEqual(metrics["f1_macro"], (2 / 3 + 1 / 2 + 2 / 3) / 3)

    def test_imbalance_and_classes_absent_from_true_labels(self):
        cases = [
            ([0] * 8 + [1] * 2, [0] * 10, 0.8, 0.5, 4 / 9),
            ([0, 0], [0, 2], 0.5, 0.5, 2 / 3),
            ([0, 0, 1], [0, 0, 1], 1.0, 1.0, 1.0),
        ]
        for truth, prediction, accuracy, balanced, f1 in cases:
            with self.subTest(truth=truth, prediction=prediction):
                logits = torch.full((len(truth), 3), -2.0)
                logits[torch.arange(len(truth)), torch.tensor(prediction)] = 2.0
                batches = torch.utils.data.DataLoader(
                    torch.utils.data.TensorDataset(logits, torch.tensor(truth)), batch_size=3)
                _, metrics = evaluate(torch.nn.Identity(), batches, "cpu")
                self.assertAlmostEqual(metrics["accuracy"], accuracy)
                self.assertAlmostEqual(metrics["balanced_accuracy"], balanced)
                self.assertAlmostEqual(metrics["f1_macro"], f1)


if __name__ == "__main__":
    unittest.main()
