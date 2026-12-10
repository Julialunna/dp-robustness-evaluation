"""Treino CVAE/MLP e integração FedAvg em CPU; somente DINOv2 é substituído."""
import copy
import builtins
from contextlib import contextmanager
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from flwr.common import (Code, Context, EvaluateRes, FitRes, RecordDict, Status,
                         ndarrays_to_parameters, parameters_to_ndarrays)
from flwr.server import Server
from flwr.server.client_manager import SimpleClientManager

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from client import FlowerClient
from federado_dados import (cached_synthetic, experiment_dir, load_client_partition,
                            load_config, synthetic_path)
from federado_embeddings import read_embeddings, real_embeddings
from federado_gerador import prepare_client
from federado_modelo import build_model, classifier_spec, get_weights, loader, set_weights
from server import make_server_app
import extrator


@contextmanager
def without_diffusion():
    original = builtins.__import__

    def checked(name, *args, **kwargs):
        if name in ("difusao", "gerar"):
            raise AssertionError(f"Importação inesperada no modo de embeddings: {name}")
        return original(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=checked):
        yield


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name).resolve()
        self.cfg = load_config(Path(__file__).resolve().parents[1] / "config_federado.json")
        self.cfg.update(data=str(self.folder), output=str(self.folder / "output"), auto_download=False,
                        device="cpu", client_gpus=0.0, size=8, num_clients=2, partition="iid",
                        rounds=2, batch_size=4, local_epochs=1, use_synthetic=True,
                        robustness={"enabled": False})
        self.cfg["mlp"].update(hidden_dims=[16, 8], dropout=0.2)
        self.cfg["generator"].update(cvae_epochs=1, hidden=8, latent=2, cvae_batch=4)
        rng = np.random.default_rng(19)
        self.images = rng.integers(0, 256, (24, 8, 8, 3), dtype=np.uint8)
        self.labels = np.array([0, 1, 2] * 8, dtype=np.int64)
        np.savez(self.folder / "pathmnist_8.npz", **{
            key: value for split in ("train", "val", "test")
            for key, value in ((f"{split}_images", self.images),
                               (f"{split}_labels", self.labels[:, None]))})
        metadata = self.folder / "metadata"
        metadata.mkdir()
        (metadata / "pathmnist.json").write_text(json.dumps({
            "n_classes": 3, "n_channels": 3, "labels": {str(i): str(i) for i in range(3)}}))
        self.backbone = patch("extrator.construir", return_value=object()).start()
        self.extract = patch("extrator.extrair", side_effect=self.features).start()
        self.addCleanup(patch.stopall)

    def features(self, backbone, images, device, **kwargs):
        ids = images.reshape(len(images), -1).mean(1) / 255
        dims = extrator.DIMS[self.cfg["generator"]["backbone"]]
        return np.sin(np.arange(dims)[None, :] + ids[:, None]).astype(np.float32)

    def test_config_and_mlp_support_small_batches_and_weight_roundtrip(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "config_federado.json")
        cfg["robustness"]["enabled"] = False
        net = build_model(cfg, 3, 3)
        widths = [(m.in_features, m.out_features) for m in net if isinstance(m, torch.nn.Linear)]
        self.assertEqual(widths, [(384, 512), (512, 256), (256, 128), (128, 3)])
        self.assertFalse(any(isinstance(m, torch.nn.BatchNorm1d) for m in net))
        self.assertEqual(tuple(net(torch.randn(1, 384)).shape), (1, 3))
        clone = build_model(cfg, 3, 3)
        set_weights(clone, get_weights(net))
        x = torch.randn(3, 384)
        net.eval()
        clone.eval()
        torch.testing.assert_close(net(x), clone(x))
        sample = np.full((1, 384), 127.5, dtype=np.float32)
        batch, _ = next(iter(loader(sample, np.array([0]), 1, input_space="embeddings")))
        self.assertTrue(torch.all(batch == 127.5))

    def test_config_validation_and_legacy_image_default(self):
        path = self.folder / "config.json"
        cfg = copy.deepcopy(self.cfg)
        del cfg["input_space"]
        cfg["robustness"]["enabled"] = False
        path.write_text(json.dumps(cfg))
        self.assertEqual(load_config(path)["input_space"], "images")
        for keys, value in [(('input_space',), 'bad'), (('mlp', 'hidden_dims'), [0]),
                            (('mlp', 'dropout'), 1), (('mlp', 'weight_decay'), -1)]:
            invalid = copy.deepcopy(self.cfg)
            target = invalid
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            path.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                load_config(path)

    def test_cvae_generates_original_space_embeddings_without_diffusion(self):
        folder = self.folder / "client_000"
        folder.mkdir()
        with without_diffusion():
            prepare_client(self.cfg, 0, self.images, self.labels, folder)
        embeddings, labels = cached_synthetic(self.cfg, self.folder, 0)
        self.assertEqual(embeddings.shape, (24, 384))
        self.assertEqual(embeddings.dtype, np.float32)
        np.testing.assert_array_equal(np.bincount(labels), np.bincount(self.labels))
        self.assertTrue(np.isfinite(embeddings).all())
        self.assertEqual({p.name for p in folder.iterdir()}, {"synthetic_embeddings.npz"})
        self.extract.reset_mock()
        with patch("client.prepare_client", side_effect=AssertionError("CVAE repetido")):
            FlowerClient(self.cfg, self.folder, 0, 3, 3).prepare_data()
        self.extract.assert_not_called()

    def test_empty_generator_validation_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "validação interna"):
            prepare_client(self.cfg, 0, self.images[:3], np.arange(3), self.folder)
        self.backbone.assert_not_called()

    def test_real_embeddings_cache_is_reused_and_respects_eval_limit(self):
        expected_images, expected_labels = load_client_partition(self.cfg, 0, split="val")
        features, labels = real_embeddings(self.cfg, self.folder, "val", 0)
        np.testing.assert_array_equal(features, self.features(None, expected_images, "cpu"))
        np.testing.assert_array_equal(labels, expected_labels)
        self.extract.reset_mock()
        real_embeddings(self.cfg, self.folder, "val", 0)
        self.extract.assert_not_called()
        self.cfg["limit_eval"] = 8
        limited, _ = real_embeddings(self.cfg, self.folder, "val", 0)
        self.assertEqual(len(limited), 4)
        self.extract.assert_called_once()
        self.assertFalse(synthetic_path(self.cfg, self.folder, 0).exists())

    def test_embedding_cache_rejects_wrong_dimension(self):
        path = self.folder / "invalid.npz"
        np.savez(path, embeddings=np.zeros((2, 32), np.float32), labels=np.array([0, 1]))
        with self.assertRaisesRegex(ValueError, "384"):
            read_embeddings(path, self.cfg)

    def test_signature_ignores_diffusion_and_mlp_settings_in_embedding_mode(self):
        root = experiment_dir(self.cfg)
        self.cfg["generator"]["warmup"] += 1
        self.cfg["generator"]["diffusion_epochs"] += 1
        self.cfg["mlp"]["hidden_dims"] = [32, 16]
        self.assertEqual(root, experiment_dir(self.cfg))
        self.cfg["generator"]["cvae_epochs"] += 1
        self.assertNotEqual(root, experiment_dir(self.cfg))
        self.cfg["use_synthetic"] = False
        self.assertNotEqual(root, experiment_dir(self.cfg))
        self.cfg["input_space"] = "images"
        self.assertNotEqual(root, experiment_dir(self.cfg))

    def test_launcher_prepares_backbone_for_real_embeddings_but_not_real_images(self):
        import federado
        for space in ("embeddings", "images"):
            with self.subTest(space=space):
                cfg = copy.deepcopy(self.cfg)
                cfg.update(input_space=space, use_synthetic=False)
                root = experiment_dir(cfg)

                def simulate(**kwargs):
                    run = next((root / "runs").iterdir())
                    (run / "classifier.pt").write_bytes(b"checkpoint do transporte simulado")

                self.backbone.reset_mock()
                with patch("federado.load_config", return_value=cfg), \
                        patch("federado.run_simulation", side_effect=simulate) as simulation, \
                        patch("sys.stdout", new_callable=io.StringIO):
                    federado.main([])
                simulation.assert_called_once()
                if space == "embeddings":
                    self.backbone.assert_called_once_with(cfg["generator"]["backbone"], cfg["data"], "cpu")
                else:
                    self.backbone.assert_not_called()

    def test_real_embedding_baseline_and_both_image_modes_still_train(self):
        for space, synthetic in (("embeddings", False), ("images", False), ("images", True)):
            with self.subTest(space=space, synthetic=synthetic):
                cfg = copy.deepcopy(self.cfg)
                cfg.update(input_space=space, use_synthetic=synthetic, classifier_width=4)
                root = self.folder / f"{space}-{synthetic}"
                if synthetic:
                    images, labels = load_client_partition(cfg, 0)
                    cache = synthetic_path(cfg, root, 0)
                    cache.parent.mkdir(parents=True)
                    np.savez(cache, images=images, labels=labels)
                weights = get_weights(build_model(cfg, 3, 3))
                with patch("client.prepare_client", side_effect=AssertionError("Geração inesperada")):
                    result, count, metrics = FlowerClient(cfg, root, 0, 3, 3).fit(weights, {"server_round": 1})
                self.assertEqual(count, 12)
                self.assertTrue(np.isfinite(metrics["train_loss"]))
                self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(weights, result)))

    def test_two_fedavg_rounds_train_evaluate_and_save_reloadable_checkpoint(self):
        root = experiment_dir(self.cfg)
        run = root / "run"
        run.mkdir()
        context = Context(run_id=0, node_id=0, node_config={}, state=RecordDict(), run_config={})
        split_calls = []
        original_real = real_embeddings

        def record_split(cfg, root, split, cid=None):
            split_calls.append((split, cid))
            return original_real(cfg, root, split, cid)

        with patch("federado_embeddings.real_embeddings", side_effect=record_split), \
                without_diffusion():
            strategy = make_server_app(self.cfg, root, 3, 3, run)._server_fn(context).strategy
            server = Server(client_manager=SimpleClientManager(), strategy=strategy)

            def fit_round(server_round, **kwargs):
                weights = parameters_to_ndarrays(server.parameters)
                results = []
                for cid in range(2):
                    updated, count, metrics = FlowerClient(self.cfg, root, cid, 3, 3).fit(
                        weights, {"server_round": server_round})
                    results.append((None, FitRes(status=Status(code=Code.OK, message=""),
                        parameters=ndarrays_to_parameters(updated), num_examples=count, metrics=metrics)))
                parameters, metrics = strategy.aggregate_fit(server_round, results, [])
                expected = [sum(res.num_examples * arr for (_, res), arr in zip(results, arrays)) / 24
                            for arrays in zip(*(parameters_to_ndarrays(r.parameters) for _, r in results))]
                for actual, weighted in zip(parameters_to_ndarrays(parameters), expected):
                    np.testing.assert_allclose(actual, weighted, atol=1e-6)
                return parameters, metrics, (results, [])

            def evaluate_round(server_round, **kwargs):
                self.assertNotIn(("test", None), split_calls)
                results = []
                with patch("client.prepare_client", side_effect=AssertionError("CVAE na avaliação")):
                    for cid in range(2):
                        loss, count, metrics = FlowerClient(self.cfg, root, cid, 3, 3).evaluate(
                            parameters_to_ndarrays(server.parameters), {})
                        results.append((None, EvaluateRes(status=Status(code=Code.OK, message=""),
                            loss=loss, num_examples=count, metrics=metrics)))
                loss, metrics = strategy.aggregate_evaluate(server_round, results, [])
                return loss, metrics, (results, [])

            with patch.object(server, "fit_round", side_effect=fit_round), \
                    patch.object(server, "evaluate_round", side_effect=evaluate_round):
                server.fit(num_rounds=2, timeout=None)

        self.assertEqual(split_calls.count(("test", None)), 1)
        # Duas extrações de treino, uma val central, duas val locais, um test central.
        self.assertEqual(self.extract.call_count, 6)
        records = json.loads((run / "history.json").read_text())
        self.assertEqual([r["status"] for r in records], ["initial", "trained", "completed"])
        self.assertEqual(set(records[-1]["client_validation"]), {"client_000", "client_001"})
        self.assertIn("test_f1_macro", records[-1])
        summary = json.loads((run / "metric.json").read_text())
        self.assertEqual(set(summary), {"test_loss", "test_accuracy",
                                        "test_balanced_accuracy", "test_f1_macro"})
        self.assertEqual(summary, {name: records[-1][name] for name in summary})
        checkpoint = torch.load(run / "classifier.pt", map_location="cpu", weights_only=False)
        self.assertEqual(checkpoint["model_spec"], classifier_spec(self.cfg, 3, 3))
        restored = build_model(checkpoint["config"], checkpoint["channels"], checkpoint["classes"])
        restored.load_state_dict(checkpoint["state_dict"])
        self.assertEqual(tuple(restored(torch.randn(1, 384)).shape), (1, 3))


if __name__ == "__main__":
    unittest.main()
