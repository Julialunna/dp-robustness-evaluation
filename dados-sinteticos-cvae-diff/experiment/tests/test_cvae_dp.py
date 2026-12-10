"""Testes pequenos do CVAE com Opacus, sem dados reais ou simulação federada."""
import builtins
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from opacus import PrivacyEngine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cvae
from federado_dados import experiment_dir, load_config


class CVAEDPTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = np.random.default_rng(42).normal(size=(32, 6)).astype(np.float32)
        self.y = np.arange(32) % 2
        self.dp = {"enabled": True, "epsilon": 8.0, "delta": 1e-5, "max_grad_norm": 1.0}
        self.kwargs = dict(latente=2, oculta=8, epocas=2, lote=8, seed=0,
                           device="cpu", log=lambda *args: None)

    def test_private_training_covers_encoder_decoder_and_returns_standard_cvae(self):
        torch.manual_seed(0)
        initial = cvae.CVAE(6, 2, 2, 8)
        engine = PrivacyEngine()
        with patch("opacus.PrivacyEngine", return_value=engine), \
                patch.object(engine, "make_private_with_epsilon", wraps=engine.make_private_with_epsilon) as private:
            model, history, epoch = cvae.treinar(self.x, self.y, self.x[:8], self.y[:8], 2,
                                                **self.kwargs, dp=self.dp)
        args = private.call_args.kwargs
        self.assertIsInstance(args["optimizer"], torch.optim.Adam)
        self.assertTrue(all(group["lr"] == 0.001 for group in args["optimizer"].param_groups))
        self.assertEqual(args["epochs"], 2)
        self.assertEqual(args["data_loader"].batch_size, 8)
        self.assertEqual(args["target_epsilon"], 8.0)
        self.assertEqual(args["target_delta"], 1e-5)
        self.assertEqual(args["max_grad_norm"], 1.0)
        protected = {id(p) for group in args["optimizer"].param_groups for p in group["params"]}
        self.assertEqual(protected, {id(p) for p in model.parameters()})
        for name in ("encoder", "decoder"):
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(
                getattr(initial, name).parameters(), getattr(model, name).parameters())))
        self.assertIs(type(model), cvae.CVAE)
        self.assertEqual(len(history), 2)
        self.assertEqual(epoch, min(history, key=lambda row: row["val_perda"])["epoca"])
        self.assertTrue(all(torch.isfinite(value).all() for value in model.state_dict().values()))
        self.assertFalse(any(layer._forward_hooks or layer._backward_hooks for layer in model.modules()))
        self.assertEqual(tuple(model.gerar(torch.tensor([0, 1])).shape), (2, 6))
        self.assertLessEqual(engine.get_epsilon(1e-5), 8.01)
        self.assertEqual(sum(steps for _, _, steps in engine.accountant.history), 8)

    def test_disabled_dp_does_not_import_opacus_or_change_results(self):
        original_import = builtins.__import__

        def no_opacus(name, *args, **kwargs):
            if name == "opacus" or name.startswith("opacus."):
                raise AssertionError("Importação Opacus com DP desativada")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=no_opacus):
            plain, history, epoch = cvae.treinar(self.x, self.y, self.x[:8], self.y[:8], 2, **self.kwargs)
            disabled, again, selected = cvae.treinar(self.x, self.y, self.x[:8], self.y[:8], 2,
                **self.kwargs, dp={**self.dp, "enabled": False})
        self.assertEqual(epoch, selected)
        for key in plain.state_dict():
            self.assertTrue(torch.equal(plain.state_dict()[key], disabled.state_dict()[key]))
        for before, after in zip(history, again):
            self.assertEqual({k: v for k, v in before.items() if k != "segundos"},
                             {k: v for k, v in after.items() if k != "segundos"})

    def test_poisson_empty_batches_still_complete_private_steps(self):
        sizes = []
        original = cvae.CVAE.forward

        def record_batch(model, x, y):
            sizes.append(len(y))
            return original(model, x, y)

        with patch.object(cvae.CVAE, "forward", new=record_batch):
            model, history, _ = cvae.treinar(self.x[:4], self.y[:4], self.x[:8], self.y[:8], 2,
                **{**self.kwargs, "lote": 1}, dp=self.dp)
        self.assertEqual(len(sizes), 8)
        self.assertIn(0, sizes)
        self.assertTrue(all(np.isfinite(row["treino_perda"]) for row in history))
        self.assertTrue(all(torch.isfinite(value).all() for value in model.state_dict().values()))

    def test_configuration_and_caches_separate_privacy_settings(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "config_federado.json")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg.update(data=str(root), output=str(root / "output"), auto_download=False, size=8,
                       use_synthetic=True)
            np.savez(root / "pathmnist_8.npz", train_images=np.zeros((4, 8, 8, 3), np.uint8),
                     train_labels=np.array([0, 1, 0, 1]))
            for space in ("images", "embeddings"):
                cfg["input_space"] = space
                cfg["generator"]["dp"] = {**self.dp, "enabled": False}
                signatures = {experiment_dir(cfg)}
                for changed in (self.dp, {**self.dp, "epsilon": 4}, {**self.dp, "delta": 1e-6},
                                {**self.dp, "max_grad_norm": 0.5}):
                    cfg["generator"]["dp"] = changed.copy()
                    signatures.add(experiment_dir(cfg))
                self.assertEqual(len(signatures), 5)
            path = root / "config.json"
            for key, invalid in (("enabled", "false"), ("epsilon", 0), ("delta", 1),
                                 ("max_grad_norm", -1)):
                candidate = copy.deepcopy(cfg)
                candidate["generator"]["dp"][key] = invalid
                path.write_text(json.dumps(candidate))
                with self.assertRaises(ValueError):
                    load_config(path)


if __name__ == "__main__":
    unittest.main()
