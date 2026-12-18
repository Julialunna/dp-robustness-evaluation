"""Orquestração em processos reais, sem GPU, Flower ou download de dados."""
import io
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dados
import experiment


FAKE_TRAINER = '''\
import argparse
import json
import os
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path)
cfg = json.loads(parser.parse_args().config.read_text())
output = Path(cfg["output"])
assert not output.exists(), "Saída antiga reutilizada"
output.mkdir(parents=True)
if cfg.get("fail_first"):
    marker = Path(cfg["fail_first"])
    if not marker.exists():
        marker.write_text("failed")
        sys.exit(7)
if cfg.get("omit_metric"):
    sys.exit(0)
run = output / "signature" / "runs" / "execution"
run.mkdir(parents=True)
metric = {"test_loss": 1.0, "test_accuracy": 0.5,
          "test_balanced_accuracy": 0.6, "test_f1_macro": 0.4}
options = cfg.get("robustness", {})
if options.get("enabled", False):
    metric["robustness"] = {"noise": "gaussian", "noise_seed": options["noise_seed"],
        "conditions": [{"sigma": sigma, "loss": 1.0, "accuracy": 0.5,
                        "balanced_accuracy": 0.6, "f1_macro": 0.4}
                       for sigma in options.get("sigmas", [0.0, 0.08, 0.16, 0.28])]}
(run / "metric.json").write_text(json.dumps(metric))
(run / "history.json").write_text(json.dumps([
    {"round": cfg["rounds"], "status": "completed"}]))
(run / "classifier.pt").write_bytes(b"checkpoint ficticio; nenhum treinamento executado")
(output / "process.json").write_text(json.dumps({
    "pid": os.getpid(), "hash_seed": os.environ["PYTHONHASHSEED"], "config": cfg}))
'''


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name).resolve()
        self.config = self.folder / "config.json"
        self.cfg = {"seed": 42, "data": "dataset", "output": "results", "rounds": 2,
                    "limit_eval": 0, "robustness": {"enabled": True, "sigmas": [0, 0.08]}}
        self.write_config()
        trainer = self.folder / "fake_trainer.py"
        trainer.write_text(FAKE_TRAINER)
        self.addCleanup(patch.stopall)
        patch.object(experiment, "TRAINING_SCRIPT", trainer).start()
        patch("sys.stdout", new_callable=io.StringIO).start()
        patch("sys.stderr", new_callable=io.StringIO).start()

    def write_config(self):
        self.config.write_text(json.dumps(self.cfg))

    def run_group(self, runs=3, **kwargs):
        group = experiment.run_experiment(self.config, runs=runs, **kwargs)
        return group, json.loads((group / "summary.json").read_text())

    def test_separate_processes_configs_outputs_and_fixed_noise(self):
        original = self.config.read_bytes()
        group, summary = self.run_group()
        self.assertEqual(summary["completed_runs"], 3)
        self.assertEqual(len(set(summary["seeds"])), 3)
        processes = []
        for record in summary["runs"]:
            process = json.loads((Path(record["output"]) / "process.json").read_text())
            processes.append(process)
            cfg = process["config"]
            self.assertEqual(cfg["seed"], record["seed"])
            self.assertEqual(process["hash_seed"], str(record["seed"]))
            self.assertEqual(cfg["data"], str(self.folder / "dataset"))
            self.assertEqual(cfg["limit_eval"], 0)
            self.assertEqual(cfg["robustness"]["noise_seed"], 42)
            self.assertEqual(cfg["robustness"]["sigmas"], [0, 0.08])
            self.assertTrue(Path(record["run_dir"]).is_relative_to(group))
            self.assertNotEqual(process["pid"], os.getpid())
        self.assertEqual(len({p["pid"] for p in processes}), 3)
        self.assertEqual(len({p["config"]["output"] for p in processes}), 3)
        self.assertEqual(self.config.read_bytes(), original)
        self.assertEqual(summary["statistics"]["clean"]["accuracy"]["n"], 3)
        self.assertEqual(summary["statistics"]["robustness"]["noise_seed"], 42)

    def test_same_base_seed_reproduces_seed_plan_but_never_reuses_outputs(self):
        first_group, first = self.run_group(runs=2)
        second_group, second = self.run_group(runs=2)
        _, different = self.run_group(runs=2, base_seed=43)
        self.assertEqual(first["seeds"], second["seeds"])
        self.assertNotEqual(first["seeds"], different["seeds"])
        self.assertNotEqual(first_group, second_group)
        self.assertTrue(set(r["output"] for r in first["runs"]).isdisjoint(
            r["output"] for r in second["runs"]))

    def test_explicit_noise_seed_survives_base_seed_override(self):
        self.cfg["robustness"]["noise_seed"] = 77
        self.write_config()
        _, summary = self.run_group(runs=1, base_seed=99)
        self.assertEqual(summary["statistics"]["robustness"]["noise_seed"], 77)
        self.assertIsNone(summary["statistics"]["clean"]["accuracy"]["std"])

    def test_failure_propagates_and_stops_remaining_executions(self):
        self.cfg["fail_first"] = str(self.folder / "failed_marker")
        self.write_config()
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_group(runs=3)
        self.assertEqual(error.exception.returncode, 7)
        summary_path = next((self.folder / "results" / "experiments").glob("*/summary.json"))
        summary = json.loads(summary_path.read_text())
        self.assertEqual(summary["completed_runs"], 0)
        self.assertEqual(sum(Path(row["output"]).exists() for row in summary["runs"]), 1)

    def test_missing_final_result_propagates(self):
        self.cfg["omit_metric"] = True
        self.write_config()
        with self.assertRaises(StopIteration):
            self.run_group(runs=1)

    def test_interrupt_keeps_manifest_and_stops_remaining_executions(self):
        with patch("experiment.subprocess.run", side_effect=KeyboardInterrupt) as child:
            with self.assertRaises(KeyboardInterrupt):
                self.run_group(runs=3)
        child.assert_called_once()
        summary_path = next((self.folder / "results" / "experiments").glob("*/summary.json"))
        summary = json.loads(summary_path.read_text())
        self.assertEqual(len(summary["seeds"]), 3)
        self.assertEqual(summary["completed_runs"], 0)

    def test_cli_status_and_custom_output(self):
        output = self.folder / "custom"
        experiment.main(["--config", str(self.config), "--runs", "1", "--output", str(output)])
        self.assertEqual(len(list(output.glob("*/summary.json"))), 1)
        self.cfg["omit_metric"] = True
        self.write_config()
        with self.assertRaises(StopIteration):
            experiment.main(["--config", str(self.config), "--runs", "1", "--output", str(output)])

    def test_invalid_run_counts_and_sampled_test_are_rejected_before_launch(self):
        for runs in (0, -1):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                self.run_group(runs=runs)
        self.cfg["limit_eval"] = 10
        self.write_config()
        with patch("experiment.subprocess.run") as child:
            with self.assertRaisesRegex(ValueError, "limit_eval=0"):
                self.run_group()
        child.assert_not_called()


class HuggingFacePreparationTests(unittest.TestCase):
    def rows(self, split):
        return [{"image": np.full((64, 64, 3), value, dtype=np.uint8),
                 "label": label, "split": split} for value, label in ((20, 2), (40, 8))]

    def download(self, folder):
        spec = {**dados.HF_PATHMNIST, "counts": {split: 2 for split in ("train", "val", "test")}}
        dataset = {split: self.rows(split) for split in spec["counts"]}
        loader = unittest.mock.Mock(return_value=dataset)
        with patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=loader)}), \
                patch.object(dados, "HF_PATHMNIST", spec):
            target = dados.caminho_npz("pathmnist", 64, folder, str(Path(folder) / "run" / "dados"))
        loader.assert_called_once_with(spec["repo"], revision=spec["revision"])
        return target, dataset

    def test_download_is_shared_and_preserves_splits_pixels_labels_and_source(self):
        with tempfile.TemporaryDirectory() as folder:
            target, dataset = self.download(folder)
            self.assertEqual(Path(target), Path(folder) / "pathmnist_64.npz")
            for split in dataset:
                images, labels = dados.carregar(target, split)
                np.testing.assert_array_equal(images[0], dataset[split][0]["image"])
                np.testing.assert_array_equal(labels, [2, 8])
            with np.load(target) as source:
                self.assertEqual(source["source_repo"].item(), dados.HF_PATHMNIST["repo"])
                self.assertEqual(source["source_revision"].item(), dados.HF_PATHMNIST["revision"])
            self.assertEqual(len(dados.nomes_das_classes("pathmnist", folder)), 9)
            with patch.object(dados, "_baixar_huggingface", side_effect=AssertionError("Download repetido")):
                for seed in (10, 20):
                    again = dados.caminho_npz("pathmnist", 64, folder, str(Path(folder) / str(seed)))
                    self.assertEqual(again, target)
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["pathmnist_64.npz"])

    def test_metadata_is_available_even_without_metadata_directory(self):
        with patch.object(dados.os.path, "exists", return_value=False):
            meta = dados.metadados("pathmnist", "missing")
        self.assertEqual(meta["n_samples"], {"train": 89996, "val": 10004, "test": 7180})
        self.assertEqual(meta["n_classes"], 9)
        self.assertEqual(meta["labels"]["8"], "colorectal adenocarcinoma epithelium")
        expected = dados.metadados("tissuemnist", "missing")
        with tempfile.TemporaryDirectory() as folder, patch.object(dados, "AQUI", folder):
            tissue = dados.metadados("tissuemnist", folder)
        for key in ("task", "n_classes", "n_channels", "labels", "n_samples"):
            self.assertEqual(tissue[key], expected[key])
        self.assertEqual(tissue["archives"]["224"]["url"], expected["archives"]["224"]["url"])
        self.assertEqual(tissue["archives"]["224"]["md5"], expected["archives"]["224"]["md5"])

    def test_cifar10_preparation_uses_stratified_split_and_existing_npz_interface(self):
        rows = [{"img": np.full((32, 32, 3), i, dtype=np.uint8), "label": i % 10}
                for i in range(120)]
        expected = {"train": rows[10:100], "val": rows[:10], "test": rows[100:]}
        splitter = unittest.mock.Mock(return_value={"train": expected["train"], "test": expected["val"]})
        loader = unittest.mock.Mock(return_value={"train": SimpleNamespace(train_test_split=splitter),
                                                  "test": expected["test"]})
        spec = {**dados.HF_CIFAR10, "counts": {split: len(items) for split, items in expected.items()}}
        with tempfile.TemporaryDirectory() as folder, \
                patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=loader)}), \
                patch.object(dados, "HF_CIFAR10", spec):
            target = dados.caminho_npz("cifar10", 32, folder, folder)
            self.assertEqual(Path(target).name, "cifar10_32.npz")
            loader.assert_called_once_with(spec["repo"], revision=spec["revision"])
            splitter.assert_called_once_with(test_size=0.1, seed=42, stratify_by_column="label")
            for split, items in expected.items():
                images, labels = dados.carregar(target, split)
                np.testing.assert_array_equal(images, np.stack([row["img"] for row in items]))
                np.testing.assert_array_equal(labels, [row["label"] for row in items])
            with np.load(target) as source:
                self.assertEqual(source["split_seed"].item(), 42)
                self.assertEqual(source["source_revision"].item(), spec["revision"])
            self.assertEqual(dados.caminho_npz("cifar10", 32, folder, folder), target)
            self.assertEqual(loader.call_count, 1)
        meta = dados.metadados("cifar10", "missing")
        self.assertEqual(meta["n_samples"], {"train": 45000, "val": 5000, "test": 10000})
        self.assertEqual(meta["n_classes"], 10)
        self.assertEqual(meta["labels"]["9"], "truck")

    def test_disabled_download_and_unsupported_size_do_not_contact_hub(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "desligado"):
                dados.caminho_npz("pathmnist", 64, folder, folder, auto_download=False)
            with self.assertRaisesRegex(SystemExit, "64x64"):
                dados.caminho_npz("pathmnist", 28, folder, folder)

    def test_existing_local_npz_for_other_datasets_is_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bloodmnist_64.npz"
            path.touch()
            self.assertEqual(dados.caminho_npz("bloodmnist", 64, folder, folder), str(path))

    def test_rejects_wrong_count_resolution_labels_and_split(self):
        with self.assertRaises(ValueError):
            dados._converter_split_hf(self.rows("train"), "train", 3)
        for field, value in (("image", np.zeros((28, 28, 3), dtype=np.uint8)),
                             ("image", np.zeros((64, 64, 3), dtype=np.float32)),
                             ("label", 9), ("label", 1.5), ("label", True),
                             ("split", "test")):
            with self.subTest(field=field, value=str(value)[:30]):
                rows = self.rows("train")
                rows[0][field] = value
                with self.assertRaises(ValueError):
                    dados._converter_split_hf(rows, "train", 2)

    def test_failed_write_does_not_publish_dataset_or_leave_partial_file(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(dados.np, "savez_compressed", side_effect=OSError("Disco cheio")):
                with self.assertRaises(OSError):
                    self.download(folder)
            self.assertEqual(list(Path(folder).iterdir()), [])


class Cifar10CLoadingTests(unittest.TestCase):
    def test_corruptions_and_severities_preserve_images_labels_and_sampling(self):
        n = dados.HF_CIFAR10["counts"]["test"]
        source_images = np.arange(5 * n * 12, dtype=np.uint8).reshape(5 * n, 2, 2, 3)
        source_labels = (np.arange(n) % 10).astype(np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "CIFAR-10-C"
            root.mkdir()
            np.save(root / "labels.npy", source_labels)
            self.assertEqual(dados.caminho_cifar10c(folder, auto_download=False), str(root))
            for corruption, offset, repeats in (("fog", 0, 5), ("gaussian_noise", 100, 1)):
                expected_images = source_images + np.uint8(offset)
                np.save(root / f"{corruption}.npy", expected_images)
                np.save(root / "labels.npy", np.tile(source_labels, repeats))
                for severity in range(1, 6):
                    with self.subTest(corruption=corruption, severity=severity):
                        images, labels = dados.carregar(root, "test", corruption=corruption, severity=severity)
                        start, stop = (severity - 1) * n, severity * n
                        np.testing.assert_array_equal(images, expected_images[start:stop])
                        np.testing.assert_array_equal(labels, source_labels)
                        self.assertEqual(labels.dtype, np.int64)
                        selected = np.sort(np.random.default_rng(42).choice(n, 7, replace=False))
                        small_images, small_labels = dados.carregar(root, "test", limite=7, seed=42,
                                                                    corruption=corruption, severity=severity)
                        np.testing.assert_array_equal(small_images, images[selected])
                        np.testing.assert_array_equal(small_labels, labels[selected])
                        del images


class RobustnessEvaluationTests(unittest.TestCase):
    def test_tissuemnistc_uses_existing_embeddings_evaluation_cache_summary_and_csv(self):
        import copy
        import torch
        from PIL import Image
        import extrator
        from federado_embeddings import real_embeddings
        from federado_robustez import evaluate_robustness
        from federado_modelo import evaluate, loader
        from run_experiments import consolidated_rows

        class Backbone(torch.nn.Module):
            def forward(self, x):
                assert x.shape[1:] == (3, 224, 224)
                return x.mean((2, 3)).repeat(1, 128)

        cfg = json.loads((Path(__file__).resolve().parents[1] / "config_federado.json").read_text())
        cfg.update(dataset="tissuemnist", size=224, num_clients=9, device="cpu", limit_eval=0)
        cfg["generator"]["embedding_batch"] = 1
        images = np.random.default_rng(7).integers(0, 256, (2, 224, 224), dtype=np.uint8)
        labels = np.array([0, 7], dtype=np.int64)
        with tempfile.TemporaryDirectory() as folder, patch("sys.stdout", new_callable=io.StringIO), \
                patch("extrator.construir", side_effect=lambda *args: Backbone()) as backbone:
            cfg["data"] = folder
            np.savez(Path(folder) / "tissuemnist_224.npz", test_images=images, test_labels=labels[:, None])
            for severity in (0, 6, True):
                with self.assertRaises(ValueError):
                    real_embeddings(cfg, folder, "test", corruption="impulse_noise", severity=severity)
            net = torch.nn.Linear(384, 8)
            before = copy.deepcopy(net.state_dict())
            clean_x, clean_y = real_embeddings(cfg, folder, "test")
            loss, clean = evaluate(net, loader(clean_x, clean_y, 2, input_space="embeddings"), "cpu")
            result = evaluate_robustness(net, cfg, folder, loss, clean)
            self.assertEqual(result["dataset"], "tissuemnistc")
            self.assertEqual(len(result["conditions"]), 40)
            self.assertEqual(backbone.call_count, 41)
            for key in before:
                torch.testing.assert_close(net.state_dict()[key], before[key])
            # Compara o ruído com a sequência RGB -> operador -> cinza do DatasetManager.
            operator = copy.deepcopy(dados.corrupcoes_tissuemnist()["impulse_noise"])
            operator.rng = np.random.default_rng(0)
            for severity in range(1, 6):
                pixels = np.stack([np.asarray(Image.fromarray(operator.apply(
                    Image.fromarray(image).convert("RGB"), severity - 1)).convert("L")) for image in images])
                expected = extrator._um_lote(Backbone(), pixels, "cpu").numpy()
                actual, actual_y = real_embeddings(cfg, folder, "test", corruption="impulse_noise", severity=severity)
                np.testing.assert_allclose(actual, expected, atol=1e-6)
                np.testing.assert_array_equal(actual_y, labels)
            cfg["seed"] += 1
            self.assertEqual(evaluate_robustness(net, cfg, folder, loss, clean), result)
            self.assertEqual(backbone.call_count, 41)
            metric = {"test_loss": loss, **{f"test_{key}": value for key, value in clean.items()}, "robustness": result}
            records = [{"metric": metric}, {"metric": metric}]
            summary = experiment.summarize(records)
            self.assertEqual(summary["robustness"]["overall"]["accuracy"]["n"], 2)
            rows = list(consolidated_rows(cfg, records))
            self.assertEqual(len(rows), 42)
            self.assertEqual(rows[-1]["evaluation"], "tissuemnistc_overall")
            self.assertTrue(all(row["sigma"] is None for row in rows))
            for cache in Path(folder).glob("embeddings/**/*.npz"):
                with np.load(cache) as z:
                    self.assertNotIn("images", z.files)
            with patch("torchvision.datasets.utils.download_url") as download:
                destination = str(Path(folder) / "download")
                dados.caminho_npz("tissuemnist", 224, destination, destination)
                archive = dados.metadados("tissuemnist", folder)["archives"]["224"]
                download.assert_called_once_with(archive["url"], destination,
                    filename="tissuemnist_224.npz", md5=archive["md5"])

    def test_cifar10c_evaluates_all_conditions_with_the_same_model(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "config_federado.json").read_text())
        config.update(dataset="cifar10", size=32)
        clean = {"accuracy": 0.9, "balanced_accuracy": 0.8, "f1_macro": 0.7}
        metrics = {"accuracy": 0.5, "balanced_accuracy": 0.4, "f1_macro": 0.3}
        embeddings = unittest.mock.Mock(return_value=(np.zeros((1, 384), np.float32), np.array([0])))
        batches, model = object(), object()
        evaluate = unittest.mock.Mock(return_value=(0.6, metrics))
        dependencies = {
            "federado_embeddings": SimpleNamespace(real_embeddings=embeddings),
            "federado_gerador": SimpleNamespace(device_for=lambda cfg: "cpu"),
            "federado_modelo": SimpleNamespace(loader=lambda *args, **kwargs: batches, evaluate=evaluate),
        }
        path = Path(__file__).resolve().parents[1] / "federado_robustez.py"
        spec = importlib.util.spec_from_file_location("robustness_under_test", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, dependencies), patch("sys.stdout", new_callable=io.StringIO):
            spec.loader.exec_module(module)
            result = module.evaluate_robustness(model, config, Path("output"), 0.2, clean)
        self.assertEqual(result["dataset"], "cifar10c")
        conditions = result["conditions"]
        self.assertEqual(len(conditions), 75)
        self.assertEqual({(row["corruption"], row["severity"]) for row in conditions},
                         {(name, severity) for name in dados.CIFAR10C_CORRUPTIONS for severity in range(1, 6)})
        self.assertEqual(embeddings.call_count, 75)
        self.assertEqual(evaluate.call_count, 75)
        for condition, request, evaluation in zip(conditions, embeddings.call_args_list, evaluate.call_args_list):
            self.assertEqual(request.kwargs, {key: condition[key] for key in ("corruption", "severity")})
            self.assertIs(evaluation.args[0], model)
            self.assertIs(evaluation.args[1], batches)
            for name in metrics:
                self.assertAlmostEqual(condition[f"{name}_drop"], clean[name] - metrics[name])
            self.assertAlmostEqual(condition["loss_increase"], 0.4)


class SummaryTests(unittest.TestCase):
    def metric(self, value):
        return {f"test_{name}": value for name in experiment.METRICS}

    def test_mean_and_sample_standard_deviation_use_completed_runs(self):
        records = [{"metric": self.metric(v)} for v in (1, 2, 3)]
        records.append({"seed": 99})
        result = experiment.summarize(records)
        for name in experiment.METRICS:
            self.assertEqual(result["clean"][name], {"values": [1, 2, 3], "mean": 2, "std": 1, "n": 3})

    def test_noise_conditions_are_aggregated_separately(self):
        records = []
        for value in (1, 3):
            metric = self.metric(value)
            metric["robustness"] = {"noise": "gaussian", "noise_seed": 42, "conditions": [
                {"sigma": sigma, **{name: value * scale for name in experiment.METRICS}}
                for sigma, scale in ((0, 1), (0.08, 2))]}
            records.append({"metric": metric})
        result = experiment.summarize(records)["robustness"]["conditions"]
        self.assertEqual([row["sigma"] for row in result], [0, 0.08])
        self.assertEqual(result[0]["accuracy"]["mean"], 2)
        self.assertEqual(result[1]["accuracy"]["mean"], 4)
        self.assertAlmostEqual(result[1]["accuracy"]["std"], math.sqrt(8))

    def test_cifar10c_overall_averages_conditions_before_summarizing_seeds(self):
        records = []
        pairs = [(name, severity) for name in dados.CIFAR10C_CORRUPTIONS for severity in range(1, 6)]
        for clean, value, sign in ((0.9, 0.5, 1), (0.8, 0.7, -1)):
            metric = self.metric(clean)
            conditions = []
            for index, (corruption, severity) in enumerate(pairs):
                score = value + sign * (index - 37) / 1000
                conditions.append({"corruption": corruption, "severity": severity,
                    **{name: score for name in experiment.METRICS},
                    **{f"{name}_drop": clean - score for name in experiment.METRICS[1:]},
                    "loss_increase": score - clean})
            metric["robustness"] = {"dataset": "cifar10c", "conditions": conditions}
            records.append({"metric": metric})
        result = experiment.summarize([*records, {"seed": 99}])["robustness"]
        self.assertEqual(result["dataset"], "cifar10c")
        self.assertEqual(len(result["conditions"]), 75)
        self.assertEqual(result["conditions"][0]["corruption"], "gaussian_noise")
        self.assertEqual(result["conditions"][0]["severity"], 1)
        overall = result["overall"]
        for name in experiment.METRICS:
            np.testing.assert_allclose(overall[name]["values"], [0.5, 0.7])
            self.assertEqual(overall[name]["n"], 2)
            self.assertAlmostEqual(overall[name]["std"], math.sqrt(0.02))
        for name in experiment.METRICS[1:]:
            np.testing.assert_allclose(overall[f"{name}_drop"]["values"], [0.4, 0.1])
            self.assertAlmostEqual(overall[f"{name}_drop"]["std"], math.sqrt(0.045))
        single = experiment.summarize(records[:1])["robustness"]["overall"]["accuracy"]
        self.assertEqual(single["n"], 1)
        self.assertIsNone(single["std"])

        flat = experiment.flat_metrics(experiment.summarize(records))
        self.assertIn("clean_accuracy", flat)
        self.assertIn("overall_accuracy", flat)
        self.assertIn("overall_accuracy_drop", flat)
        table = experiment.format_summary_table(experiment.summarize(records), aggregation="fedprox")
        self.assertIn("[fedprox]", table)
        self.assertIn("cifar10c_all", table)

    def test_load_config_validates_aggregation_options(self):
        import federado_dados
        base = json.loads((Path(__file__).resolve().parents[1] / "config_federado.json").read_text())
        with tempfile.TemporaryDirectory() as folder:
            cfg_path = Path(folder) / "cfg.json"
            for agg in ("fedavg", "fedprox", "fednova", "feddyn"):
                cfg_path.write_text(json.dumps({**base, "aggregation": agg}))
                self.assertEqual(federado_dados.load_config(cfg_path)["aggregation"], agg)
            cfg_path.write_text(json.dumps({**base, "aggregation": "invalid"}))
            with self.assertRaises(ValueError):
                federado_dados.load_config(cfg_path)

if __name__ == "__main__":
    unittest.main()
