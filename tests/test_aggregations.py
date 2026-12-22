"""Agregações, estado local e avaliações finais nas duas cópias do pacote."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from flwr.common import (Code, Context, EvaluateRes, FitRes, RecordDict, Status,
                         ndarrays_to_parameters, parameters_to_ndarrays)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(os.environ.get("CVAE_PACKAGE_DIR", ROOT)).resolve()
sys.path.insert(0, str(PACKAGE))

import client
import federado_robustez
import server
from federado_dados import load_config
from federado_modelo import get_weights

AGGREGATIONS = ("fedavg", "fedprox", "fednova", "feddyn")


def fit_result(weights, count, tau=1):
    return (None, FitRes(status=Status(code=Code.OK, message=""),
                        parameters=ndarrays_to_parameters(weights), num_examples=count,
                        metrics={"train_loss": 1.0, "tau": tau}))


class AggregationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.cfg = load_config(ROOT / "config_federado.json")
        self.cfg.update(device="cpu", input_space="embeddings",
                        use_synthetic=False, classifier_lr=0.1, batch_size=2, local_epochs=2)
        self.cfg["mlp"].update(hidden_dims=[4], dropout=0.0, weight_decay=0.0)

    def strategy(self, aggregation, initial=(10.0, -2.0), **kwargs):
        return server.StrictFedAvg(record_round=lambda *args: None,
            on_evaluate_success=lambda *args: None, aggregation=aggregation,
            initial_parameters=ndarrays_to_parameters([np.array(initial, dtype=np.float32)]), **kwargs)

    def local_client(self, aggregation, state_dir=None):
        cfg = {**self.cfg, "aggregation": aggregation}
        local = client.FlowerClient(cfg, self.folder, 0, 3, 2, state_dir=state_dir)
        local.net = torch.nn.Linear(2, 2)
        with torch.no_grad():
            for parameter in local.net.parameters():
                parameter.zero_()
        local.inputs = np.ones((8, 2), dtype=np.float32)
        local.labels = np.zeros(8, dtype=np.int64)
        local.n = len(local.labels)
        return local

    def test_fedavg_and_fedprox_use_sample_weighted_server_average(self):
        results = [fit_result([np.array([2.0, 4.0], np.float32)], 1),
                   fit_result([np.array([6.0, 8.0], np.float32)], 3)]
        for aggregation in ("fedavg", "fedprox"):
            with self.subTest(aggregation=aggregation):
                parameters, _ = self.strategy(aggregation).aggregate_fit(1, results, [])
                np.testing.assert_allclose(parameters_to_ndarrays(parameters)[0], [5, 7])

    def test_fednova_normalizes_unequal_local_steps(self):
        strategy = self.strategy("fednova")
        results = [fit_result([np.array([8.0, 0.0], np.float32)], 1, tau=2),
                   fit_result([np.array([7.0, 1.0], np.float32)], 3, tau=6)]
        parameters, _ = strategy.aggregate_fit(1, results, [])
        # p=(1/4,3/4), tau_eff=5; a média simples daria (7.25,0.75).
        expected = np.array([6.875, 1.125], np.float32)
        np.testing.assert_allclose(parameters_to_ndarrays(parameters)[0], expected)
        np.testing.assert_array_equal(strategy.current_weights[0], expected)

    def test_feddyn_keeps_server_correction_across_partial_rounds(self):
        strategy = self.strategy("feddyn", initial=(0.0, 0.0), num_clients=4, feddyn_alpha=0.2)
        results = [fit_result([np.array([1.0, -1.0], np.float32)], 1),
                   fit_result([np.array([3.0, -3.0], np.float32)], 3)]
        parameters, _ = strategy.aggregate_fit(1, results, [])
        np.testing.assert_allclose(parameters_to_ndarrays(parameters)[0], [3, -3])
        np.testing.assert_allclose(strategy.feddyn_h[0], [-0.2, 0.2])
        results = [fit_result([np.array([4.0, -4.0], np.float32)], 1),
                   fit_result([np.array([2.0, -2.0], np.float32)], 3)]
        parameters, _ = strategy.aggregate_fit(2, results, [])
        np.testing.assert_allclose(parameters_to_ndarrays(parameters)[0], [4, -4])

    def test_fedprox_restricts_local_drift_after_multiple_steps(self):
        distances = {}
        for aggregation in ("fedavg", "fedprox"):
            local = self.local_client(aggregation)
            local.cfg["fedprox_mu"] = 2.0
            weights, count, _ = local.fit(get_weights(local.net), {"server_round": 1})
            self.assertEqual(count, 8)
            distances[aggregation] = sum(float(np.square(w).sum()) for w in weights)
        self.assertGreater(distances["fedavg"], distances["fedprox"])
        self.assertGreater(distances["fedprox"], 0)

    def test_fednova_reports_actual_local_steps(self):
        local = self.local_client("fednova")
        _, count, metrics = local.fit(get_weights(local.net), {"server_round": 1})
        self.assertEqual(count, 8)
        self.assertEqual(metrics["tau"], 8)

    def test_feddyn_state_survives_client_recreation_and_stays_inside_the_run(self):
        run = self.folder / "run"
        first = self.local_client("feddyn", run)
        initial = get_weights(first.net)
        weights, _, _ = first.fit(initial, {"server_round": 1})
        expected = [-first.cfg.get("feddyn_alpha", 0.01) * (after - before)
                    for before, after in zip(initial, weights)]
        second = self.local_client("feddyn", run)
        for actual, target in zip(second._load_feddyn_grad(), expected):
            np.testing.assert_allclose(actual.numpy(), target)
        fresh = self.local_client("feddyn", self.folder / "another_run")
        self.assertTrue(all(torch.count_nonzero(grad) == 0 for grad in fresh._load_feddyn_grad()))

    def test_all_aggregations_abort_failed_rounds(self):
        for aggregation in AGGREGATIONS:
            with self.subTest(aggregation=aggregation), self.assertRaisesRegex(RuntimeError, "rejeitada"):
                self.strategy(aggregation).aggregate_fit(1, [], [RuntimeError("cliente falhou")])


class FinalCorruptionTests(unittest.TestCase):
    def test_every_aggregation_evaluates_both_benchmarks_with_final_cnn_or_mlp_weights(self):
        torch.set_num_threads(1)
        for aggregation in AGGREGATIONS:
            for dataset in ("cifar10", "tissuemnist"):
                for input_space in ("images", "embeddings"):
                    with self.subTest(aggregation=aggregation, dataset=dataset, input_space=input_space), \
                            tempfile.TemporaryDirectory() as folder:
                        self.check_run(aggregation, dataset, input_space, Path(folder))

    def check_run(self, aggregation, dataset, input_space, folder):
        cfg = load_config(ROOT / "config_federado.json")
        cfg.update(dataset=dataset, size=32 if dataset == "cifar10" else 224,
                   input_space=input_space, device="cpu",
                   classifier_width=2, num_clients=2, rounds=2, batch_size=2,
                   aggregation=aggregation, robustness={"enabled": True})
        cfg["mlp"].update(hidden_dims=[4], dropout=0.0)
        images = np.zeros((2, 8, 8, 3), dtype=np.uint8)
        features = np.zeros((2, 384), dtype=np.float32)
        labels = np.array([0, 1], dtype=np.int64)
        context = Context(run_id=0, node_id=0, node_config={}, state=RecordDict(), run_config={})
        with patch("server.load_real_split", return_value=(images, labels)), \
                patch("federado_robustez.load_real_split", return_value=(images, labels)), \
                patch("federado_embeddings.real_embeddings", return_value=(features, labels)), \
                patch("federado_robustez.real_embeddings", return_value=(features, labels)), \
                patch("federado_robustez.CIFAR10C_CORRUPTIONS", ("fog",)), \
                patch("federado_robustez.corrupcoes_tissuemnist", return_value={"brightness": object()}), \
                patch("federado_robustez.dados.TissueMNISTC", return_value=images), \
                patch("federado_robustez.dados.caminho_cifar10c", return_value="official"), \
                patch("federado_robustez.dados.carregar", return_value=(images, labels)), \
                patch("federado_robustez.evaluate_robustness", wraps=federado_robustez.evaluate_robustness) as robust:
            strategy = server.make_server_app(cfg, folder, 3, 2, folder)._server_fn(context).strategy
            parameters = strategy.initial_parameters
            strategy.evaluate(0, parameters)
            for round_number in (1, 2):
                weights = [w + 0.001 for w in parameters_to_ndarrays(parameters)]
                parameters, _ = strategy.aggregate_fit(round_number,
                    [fit_result(weights, 2, tau=2), fit_result(weights, 2, tau=2)], [])
                strategy.evaluate(round_number, parameters)
                robust.assert_not_called()
                evaluations = [(None, EvaluateRes(status=Status(code=Code.OK, message=""),
                    loss=1.0, num_examples=2, metrics={"client_id": cid, "accuracy": 0.5,
                        "balanced_accuracy": 0.5, "f1_macro": 0.5})) for cid in (0, 1)]
                strategy.aggregate_evaluate(round_number, evaluations, [])
                if round_number == 1:
                    robust.assert_not_called()
                    self.assertFalse((folder / "classifier.pt").exists())
            robust.assert_called_once()
        metric = json.loads((folder / "metric.json").read_text())
        self.assertEqual(metric["robustness"]["dataset"], f"{dataset}c")
        self.assertEqual(len(metric["robustness"]["conditions"]), 5)
        checkpoint = torch.load(folder / "classifier.pt", weights_only=False, map_location="cpu")
        self.assertEqual(checkpoint["config"]["aggregation"], aggregation)
        for actual, expected in zip(checkpoint["state_dict"].values(), parameters_to_ndarrays(parameters)):
            np.testing.assert_array_equal(actual.numpy(), expected)


class PackageParityTests(unittest.TestCase):
    def test_both_entrypoints_plan_without_training_or_writing(self):
        for folder in (ROOT, ROOT / "experiment"):
            with self.subTest(folder=folder), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "not_created"
                result = subprocess.run([sys.executable, "run_experiments.py", "--config", "config_federado.json",
                    "--partitions", "iid", "--epsilons", "3", "--runs", "1",
                    "--output", str(output), "--dry-run"], cwd=folder, text=True, capture_output=True, check=True)
                self.assertIn("Cenários: 1", result.stdout)
                self.assertIn("Dry-run concluído", result.stdout)
                self.assertFalse(output.exists())

    def test_both_folders_ship_the_same_federated_pipeline_and_dependencies(self):
        names = ("artefatos.py", "client.py", "dados.py", "experiment.py", "experiment_resume.py",
                 "federado.py", "federado_dados.py", "federado_embeddings.py", "federado_gerador.py",
                 "federado_modelo.py", "federado_robustez.py", "server.py",
                 "run_experiments.py", "requirements.txt")
        for name in names:
            with self.subTest(name=name):
                self.assertEqual((ROOT / name).read_bytes(), (ROOT / "experiment" / name).read_bytes())
        self.assertEqual(Path(client.__file__).resolve().parent, PACKAGE)

if __name__ == "__main__":
    unittest.main()
