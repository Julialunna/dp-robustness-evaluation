"""Ruído nos pixels e robustez exclusivamente após a última agregação FedAvg."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.nn.functional as F
from flwr.common import (Code, Context, EvaluateRes, FitRes, RecordDict, Status,
                         ndarrays_to_parameters, parameters_to_ndarrays)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import extrator
import federado_embeddings
import federado_robustez
from federado_dados import experiment_dir, load_config
from federado_modelo import evaluate, get_weights
from server import make_server_app


class RecordingBackbone(torch.nn.Module):
    def forward(self, x):
        self.last_input = x.clone()
        return x.mean((2, 3)).repeat(1, 128)


class NoiseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_cnn_batches_preserve_channels_scale_seed_and_original_pixels(self):
        from federado_modelo import loader

        for shape in ((5, 8, 8, 3), (5, 8, 8), (5, 8, 8, 1)):
            with self.subTest(shape=shape):
                images = np.random.default_rng(5).integers(0, 256, shape, dtype=np.uint8)
                original, labels = images.copy(), np.arange(5)
                clean = torch.cat([x for x, _ in loader(images, labels, 2)])
                untouched = torch.cat([x for x, _ in federado_robustez._image_batches(images, labels, 2)])
                torch.testing.assert_close(untouched, clean, rtol=0, atol=0)
                pixels = torch.from_numpy(images.copy()).float() / 255.0
                pixels = pixels.unsqueeze(1) if pixels.ndim == 3 else pixels.permute(0, 3, 1, 2)
                noise = np.random.default_rng(42).standard_normal(tuple(pixels.shape), dtype=np.float32)
                expected = (pixels + 0.28 * torch.from_numpy(noise)).clamp(0, 1) * 2 - 1
                for batch_size in (1, 3):
                    batches = list(federado_robustez._image_batches(
                        images, labels, batch_size, sigma=0.28, noise_seed=42))
                    actual = torch.cat([x for x, _ in batches])
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    np.testing.assert_array_equal(torch.cat([y for _, y in batches]), labels)
                np.testing.assert_array_equal(images, original)

    def test_noise_is_added_and_clipped_before_resize_and_imagenet(self):
        images = np.array([[[[0, 128, 255], [255, 128, 0]],
                            [[64, 192, 128], [128, 64, 192]]]], dtype=np.uint8)
        original = images.copy()
        noise = np.linspace(-4, 4, 3 * 2 * 2, dtype=np.float32).reshape(1, 3, 2, 2)
        rng = Mock()
        pixels = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
        corrupted = (pixels + 0.28 * torch.from_numpy(noise)).clamp(0, 1)
        expected = F.interpolate(corrupted, size=(224, 224), mode="bilinear", align_corners=False)
        normal_input = (expected - extrator.MEAN) / extrator.STD
        net = RecordingBackbone()
        with patch("extrator.F.interpolate", wraps=F.interpolate) as resize:
            def sample_noise(*args, **kwargs):
                resize.assert_not_called()
                return noise

            rng.standard_normal.side_effect = sample_noise
            extrator._um_lote(net, images, "cpu", sigma=0.28, noise_rng=rng)
        resize.assert_called_once()
        before_resize = resize.call_args.args[0]
        self.assertEqual(before_resize.dtype, torch.float32)
        self.assertEqual(tuple(before_resize.shape), (1, 3, 2, 2))
        torch.testing.assert_close(before_resize, corrupted)
        self.assertEqual(expected.min().item(), 0.0)
        self.assertEqual(expected.max().item(), 1.0)
        torch.testing.assert_close(net.last_input, normal_input)
        rng.standard_normal.assert_called_once_with((1, 3, 2, 2), dtype=np.float32)
        np.testing.assert_array_equal(images, original)

    def test_noise_statistics_and_rgb_independence(self):
        images = np.full((2, 224, 224, 3), 127, dtype=np.uint8)
        net = RecordingBackbone()
        extrator.extrair(net, images, "cpu", sigma=0.08, noise_seed=42)
        noise = (net.last_input * extrator.STD + extrator.MEAN - 127 / 255).numpy()
        self.assertAlmostEqual(float(noise.mean()), 0.0, delta=0.001)
        self.assertAlmostEqual(float(noise.std()), 0.08, delta=0.001)
        channels = noise.transpose(1, 0, 2, 3).reshape(3, -1)
        correlations = np.corrcoef(channels)
        self.assertLess(float(np.max(np.abs(correlations - np.eye(3)))), 0.02)

    def test_seed_is_reproducible_batch_independent_and_preserves_global_rng(self):
        images = np.full((5, 8, 8, 3), 127, dtype=np.uint8)
        torch.manual_seed(17)
        np.random.seed(17)
        torch_state, numpy_state = torch.get_rng_state().clone(), np.random.get_state()
        first = extrator.extrair(RecordingBackbone(), images, "cpu", lote=1, sigma=0.16, noise_seed=23)
        repeated = extrator.extrair(RecordingBackbone(), images, "cpu", lote=3, sigma=0.16, noise_seed=23)
        changed = extrator.extrair(RecordingBackbone(), images, "cpu", lote=3, sigma=0.16, noise_seed=24)
        np.testing.assert_allclose(first, repeated, atol=1e-6)
        self.assertFalse(np.array_equal(first, changed))
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
        current = np.random.get_state()
        self.assertEqual(numpy_state[0], current[0])
        np.testing.assert_array_equal(numpy_state[1], current[1])
        self.assertEqual(numpy_state[2:], current[2:])

    def test_sigma_zero_keeps_original_preprocessing(self):
        images = np.arange(2 * 8 * 8 * 3, dtype=np.uint8).reshape(2, 8, 8, 3)
        expected = F.interpolate(torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255,
                                 (224, 224), mode="bilinear", align_corners=False)
        net = RecordingBackbone()
        extrator.extrair(net, images, "cpu", sigma=0, noise_seed=99)
        torch.testing.assert_close(net.last_input, (expected - extrator.MEAN) / extrator.STD,
                                   rtol=0, atol=0)


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name).resolve()
        self.cfg = load_config(Path(__file__).resolve().parents[1] / "config_federado.json")
        self.cfg.update(dataset="pathmnist", data=str(self.folder), output=str(self.folder / "output"), auto_download=False,
                        device="cpu", client_gpus=0.0, size=8, num_clients=2, partition="iid", min_client_size=2,
                        rounds=20, batch_size=4, limit_eval=0)
        self.cfg["mlp"].update(hidden_dims=[8], dropout=0.2)
        rng = np.random.default_rng(17)
        self.images = rng.integers(0, 256, (8, 8, 8, 3), dtype=np.uint8)
        self.labels = np.array([0, 1] * 4)
        np.savez(self.folder / "pathmnist_8.npz", **{
            key: value for split in ("train", "val", "test")
            for key, value in ((f"{split}_images", self.images),
                               (f"{split}_labels", self.labels[:, None]))})
        self.backbone = patch("extrator.construir", side_effect=lambda *args: RecordingBackbone()).start()
        self.addCleanup(patch.stopall)

    def strategy(self):
        root = experiment_dir(self.cfg)
        run = root / "run"
        run.mkdir()
        context = Context(run_id=0, node_id=0, node_config={}, state=RecordDict(), run_config={})
        return make_server_app(self.cfg, root, 3, 2, run)._server_fn(context).strategy, root, run

    def fit_results(self, weights, round_number):
        results = []
        for count, change in ((4, 0.003), (2, -0.001)):
            local = [arr + round_number * change for arr in weights]
            results.append((None, FitRes(status=Status(code=Code.OK, message=""),
                parameters=ndarrays_to_parameters(local), num_examples=count, metrics={"train_loss": 1.0})))
        return results

    def local_results(self):
        return [(None, EvaluateRes(status=Status(code=Code.OK, message=""), loss=1.0,
            num_examples=4, metrics={"client_id": cid, "accuracy": 0.5,
                "balanced_accuracy": 0.5, "f1_macro": 0.5})) for cid in range(2)]

    def test_cnn_real_and_cached_synthetic_training_and_final_robustness(self):
        from client import FlowerClient
        from federado_dados import load_client_partition, synthetic_path

        self.cfg.update(input_space="images", rounds=2, classifier_width=4,
                        robustness={"enabled": True, "sigmas": [0.0, 0.16], "noise_seed": 42})
        for synthetic in (False, True):
            with self.subTest(use_synthetic=synthetic):
                self.cfg["use_synthetic"] = synthetic
                strategy, root, run = self.strategy()
                if synthetic:
                    for cid in range(2):
                        images, labels = load_client_partition(self.cfg, cid)
                        cache = synthetic_path(self.cfg, root, cid)
                        cache.parent.mkdir(parents=True)
                        np.savez(cache, images=255 - images, labels=labels)
                parameters = strategy.initial_parameters
                strategy.evaluate(0, parameters)
                with patch("federado_robustez.real_embeddings", side_effect=AssertionError("DINOv2 na CNN")), \
                        patch("client.prepare_client", side_effect=AssertionError("Cache sintético ignorado")), \
                        patch("federado_robustez._image_batches", wraps=federado_robustez._image_batches) as noisy:
                    for round_number in (1, 2):
                        clients, results = [], []
                        for cid in range(2):
                            client = FlowerClient(self.cfg, root, cid, 3, 2)
                            weights, count, metrics = client.fit(
                                parameters_to_ndarrays(parameters), {"server_round": round_number})
                            clients.append(client)
                            results.append((None, FitRes(status=Status(code=Code.OK, message=""),
                                parameters=ndarrays_to_parameters(weights), num_examples=count, metrics=metrics)))
                        parameters, _ = strategy.aggregate_fit(round_number, results, [])
                        strategy.evaluate(round_number, parameters)
                        noisy.assert_not_called()
                        evaluations = []
                        for client in clients:
                            loss, count, metrics = client.evaluate(parameters_to_ndarrays(parameters), {})
                            evaluations.append((None, EvaluateRes(status=Status(code=Code.OK, message=""),
                                loss=loss, num_examples=count, metrics=metrics)))
                        strategy.aggregate_evaluate(round_number, evaluations, [])
                        if round_number == 1:
                            noisy.assert_not_called()
                            self.assertFalse((run / "classifier.pt").exists())
                    noisy.assert_called_once()
                checkpoint = torch.load(run / "classifier.pt", map_location="cpu", weights_only=False)
                self.assertEqual(checkpoint["model_spec"]["type"], "cnn")
                for actual, expected in zip(checkpoint["state_dict"].values(), parameters_to_ndarrays(parameters)):
                    np.testing.assert_array_equal(actual.numpy(), expected)
                final = json.loads((run / "metric.json").read_text())
                self.assertEqual([c["sigma"] for c in final["robustness"]["conditions"]], [0.0, 0.16])
                self.assertTrue(all(np.isfinite(c["loss"]) for c in final["robustness"]["conditions"]))
                self.backbone.assert_not_called()

    def test_cnn_cifar10c_uses_corrupted_images_without_backbone(self):
        from federado_modelo import build_model, loader

        cfg = {**self.cfg, "dataset": "cifar10", "input_space": "images", "classifier_width": 4}
        net = build_model(cfg, 3, 2)
        loss, metrics = evaluate(net, loader(self.images, self.labels, 4), "cpu")
        with patch("federado_robustez.CIFAR10C_CORRUPTIONS", ("fog",)), \
                patch("federado_robustez.dados.caminho_cifar10c", return_value="official-test"), \
                patch("federado_robustez.dados.carregar", return_value=(self.images, self.labels)) as read, \
                patch("federado_robustez.real_embeddings", side_effect=AssertionError("DINOv2 na CNN")):
            result = federado_robustez.evaluate_robustness(net, cfg, self.folder, loss, metrics)
        self.assertEqual(result["dataset"], "cifar10c")
        self.assertEqual([c["severity"] for c in result["conditions"]], [1, 2, 3, 4, 5])
        self.assertEqual([call.kwargs["severity"] for call in read.call_args_list], [1, 2, 3, 4, 5])
        self.backbone.assert_not_called()

    def test_cache_separates_clean_sigmas_and_seeds_and_keeps_test_examples(self):
        root = experiment_dir(self.cfg)
        clean, labels = federado_embeddings.real_embeddings(self.cfg, root, "test")
        original = (root / "server" / "real_test_limit_0.npz").read_bytes()
        versions = [clean]
        for sigma, seed in ((0.08, 42), (0.16, 42), (0.08, 43)):
            features, target = federado_embeddings.real_embeddings(
                self.cfg, root, "test", sigma=sigma, noise_seed=seed)
            np.testing.assert_array_equal(labels, target)
            versions.append(features)
        self.assertEqual(self.backbone.call_count, 4)
        repeated, _ = federado_embeddings.real_embeddings(self.cfg, root, "test", sigma=0.08, noise_seed=42)
        np.testing.assert_array_equal(repeated, versions[1])
        self.assertEqual(self.backbone.call_count, 4)
        for i, left in enumerate(versions):
            for right in versions[i + 1:]:
                self.assertFalse(np.array_equal(left, right))
        self.assertEqual(len(list((root / "server").glob("*.npz"))), 4)
        self.assertEqual(original, (root / "server" / "real_test_limit_0.npz").read_bytes())
        corrupted_path = next((root / "server").glob("*sigma*"))
        np.savez(corrupted_path, embeddings=clean, labels=labels)
        with self.assertRaisesRegex(ValueError, "Cache de ruído incompatível"):
            # O arquivo adulterado não tem a identificação da condição corrompida.
            for sigma, seed in ((0.08, 42), (0.16, 42), (0.08, 43)):
                federado_embeddings.real_embeddings(self.cfg, root, "test", sigma=sigma, noise_seed=seed)

    def test_noise_rejected_for_train_val_and_local_clients(self):
        for split, cid in (("train", None), ("val", None), ("test", 0)):
            with self.assertRaisesRegex(ValueError, "somente no teste centralizado"):
                federado_embeddings.real_embeddings(self.cfg, self.folder, split, cid, sigma=0.08)
        self.backbone.assert_not_called()

    def test_post_resize_noise_cache_is_not_reused(self):
        root = experiment_dir(self.cfg)
        old = root / "server" / f"real_test_limit_0_gaussian_post_resize_v2_sigma_{float(0.08).hex()}_seed_42.npz"
        old.parent.mkdir(parents=True)
        previous = np.full((len(self.labels), 384), -123, dtype=np.float32)
        np.savez(old, embeddings=previous, labels=self.labels, sigma=0.08, noise_seed=42)
        original = old.read_bytes()
        features, labels = federado_embeddings.real_embeddings(self.cfg, root, "test", sigma=0.08, noise_seed=42)
        self.backbone.assert_called_once()
        self.assertFalse(np.array_equal(features, previous))
        np.testing.assert_array_equal(labels, self.labels)
        self.assertEqual(old.read_bytes(), original)
        self.assertEqual(len(list(old.parent.glob("*gaussian_pre_resize_v3*"))), 1)

    def test_only_round_20_uses_noise_and_every_condition_uses_final_aggregated_weights(self):
        requests, evaluations = [], []
        original = federado_embeddings.real_embeddings

        def observe_data(cfg, root, split, cid=None, **kwargs):
            requests.append((split, kwargs.get("sigma", 0)))
            return original(cfg, root, split, cid, **kwargs)

        def observe_evaluation(net, batches, device):
            evaluations.append((id(net), get_weights(net)))
            return evaluate(net, batches, device)

        with patch("federado_embeddings.real_embeddings", side_effect=observe_data), \
                patch("federado_robustez.real_embeddings", side_effect=observe_data), \
                patch("server.evaluate", side_effect=observe_evaluation), \
                patch("federado_robustez.evaluate", side_effect=observe_evaluation):
            strategy, root, run = self.strategy()
            initial = parameters_to_ndarrays(strategy.initial_parameters)
            strategy.evaluate(0, strategy.initial_parameters)
            for round_number in range(1, 21):
                results = self.fit_results(initial, round_number)
                global_parameters, _ = strategy.aggregate_fit(round_number, results, [])
                strategy.evaluate(round_number, global_parameters)
                self.assertFalse(any(split == "test" for split, _ in requests))
                self.assertFalse((run / "classifier.pt").exists())
                self.assertFalse((run / "metric.json").exists())
                strategy.aggregate_evaluate(round_number, self.local_results(), [])
                records = json.loads((run / "history.json").read_text())
                if round_number < 20:
                    self.assertFalse((run / "metric.json").exists())
                    self.assertFalse(any(sigma > 0 for _, sigma in requests))
                    self.assertNotIn("robustness", records[-1])
        self.assertEqual([sigma for split, sigma in requests if split == "test"], [0, 0.08, 0.16, 0.28])
        self.assertEqual(len(evaluations), 25)  # 21 val + 4 testes.
        final_weights = parameters_to_ndarrays(global_parameters)
        expected = [(4 * a + 2 * b) / 6 for a, b in zip(
            parameters_to_ndarrays(results[0][1].parameters), parameters_to_ndarrays(results[1][1].parameters))]
        for actual, weighted in zip(final_weights, expected):
            np.testing.assert_allclose(actual, weighted, rtol=1e-6, atol=1e-7)
        self.assertEqual(len({net_id for net_id, _ in evaluations[-4:]}), 1)
        for _, weights in evaluations[-4:]:
            for actual, target in zip(weights, final_weights):
                np.testing.assert_array_equal(actual, target)
        final = records[-1]
        summary = json.loads((run / "metric.json").read_text())
        self.assertEqual(set(summary), {"test_loss", "test_accuracy", "test_balanced_accuracy",
                                        "test_f1_macro", "robustness"})
        self.assertEqual(summary, {name: final[name] for name in summary})
        self.assertFalse((run / "metrics.json").exists())
        self.assertEqual(final["round"], 20)
        self.assertEqual(final["status"], "completed")
        self.assertFalse(any("robustness" in row for row in records[:-1]))
        conditions = final["robustness"]["conditions"]
        self.assertEqual([row["sigma"] for row in conditions], [0, 0.08, 0.16, 0.28])
        for condition in conditions:
            for name in ("accuracy", "balanced_accuracy", "f1_macro"):
                self.assertAlmostEqual(condition[f"{name}_drop"], final[f"test_{name}"] - condition[name])
            self.assertAlmostEqual(condition["loss_increase"], condition["loss"] - final["test_loss"])
        checkpoint = torch.load(run / "classifier.pt", map_location="cpu", weights_only=False)
        for actual, target in zip(checkpoint["state_dict"].values(), final_weights):
            np.testing.assert_array_equal(actual.numpy(), target)

    def test_disabled_or_absent_option_only_evaluates_clean_test(self):
        for options in (None, {"enabled": False}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as output:
                self.cfg["output"] = output
                if options is None:
                    self.cfg.pop("robustness", None)
                else:
                    self.cfg["robustness"] = options
                with patch("federado_robustez.evaluate_robustness", side_effect=AssertionError("Ruído desativado")):
                    strategy, root, run = self.strategy()
                    results = self.fit_results(parameters_to_ndarrays(strategy.initial_parameters), 20)
                    parameters, _ = strategy.aggregate_fit(20, results, [])
                    strategy.evaluate(20, parameters)
                    strategy.aggregate_evaluate(20, self.local_results(), [])
                record = json.loads((run / "history.json").read_text())[-1]
                summary = json.loads((run / "metric.json").read_text())
                self.assertEqual(set(summary), {"test_loss", "test_accuracy",
                                                "test_balanced_accuracy", "test_f1_macro"})
                self.assertEqual(summary, {name: record[name] for name in summary})
                self.assertNotIn("robustness", record)
                self.assertIn("test_accuracy", record)
                self.assertFalse(list((root / "server").glob("*sigma*")))

    def test_failed_final_local_validation_prevents_robustness_and_checkpoint(self):
        strategy, root, run = self.strategy()
        parameters, _ = strategy.aggregate_fit(20,
            self.fit_results(parameters_to_ndarrays(strategy.initial_parameters), 20), [])
        strategy.evaluate(20, parameters)
        with patch("federado_robustez.evaluate_robustness", side_effect=AssertionError("Robustez após falha")):
            with self.assertRaisesRegex(RuntimeError, "Avaliação da rodada 20 rejeitada"):
                strategy.aggregate_evaluate(20, [], [RuntimeError("falha")])
        self.assertFalse((run / "classifier.pt").exists())
        self.assertFalse((run / "metric.json").exists())
        self.assertFalse(list((root / "server").glob("*test*")))

    def test_failed_robustness_does_not_publish_final_summary_or_checkpoint(self):
        strategy, root, run = self.strategy()
        parameters, _ = strategy.aggregate_fit(20,
            self.fit_results(parameters_to_ndarrays(strategy.initial_parameters), 20), [])
        strategy.evaluate(20, parameters)
        with patch("federado_robustez.evaluate_robustness", side_effect=RuntimeError("falha no ruído")):
            with self.assertRaisesRegex(RuntimeError, "falha no ruído"):
                strategy.aggregate_evaluate(20, self.local_results(), [])
        self.assertTrue((run / "history.json").exists())
        self.assertFalse((run / "metric.json").exists())
        self.assertFalse((run / "classifier.pt").exists())

    def test_configuration_defaults_and_invalid_options(self):
        path = self.folder / "config.json"
        default = copy.deepcopy(self.cfg)
        default.pop("robustness")
        path.write_text(json.dumps(default))
        self.assertIs(load_config(path)["robustness"]["enabled"], False)
        cases = [None, {"enabled": "true"}, {"sigmas": [0, -0.1]}, {"sigmas": [0.08]},
                 {"sigmas": [0, 0.08, 0.08]}, {"sigmas": [0, float("nan")]},
                 {"sigmas": [0, True]}, {"noise_seed": -1}, {"noise_seed": True}]
        for options in cases:
            invalid = copy.deepcopy(self.cfg)
            invalid["robustness"] = options
            path.write_text(json.dumps(invalid))
            with self.subTest(options=options), self.assertRaises(ValueError):
                load_config(path)
        invalid = copy.deepcopy(self.cfg)
        invalid["input_space"] = "images"
        path.write_text(json.dumps(invalid))
        self.assertEqual(load_config(path)["input_space"], "images")


if __name__ == "__main__":
    unittest.main()
