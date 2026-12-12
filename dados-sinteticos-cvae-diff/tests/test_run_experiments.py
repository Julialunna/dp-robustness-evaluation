"""Cenários, retomada e estatísticas, sem GPU, subprocessos ou treinamentos."""
import copy
import csv
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiment
import dados
from experiment_resume import experiment_seeds, resolve_config
import run_experiments as runner
from artefatos import atomic_json


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        self.config = self.folder / "source" / "config.json"
        self.config.parent.mkdir()
        source = Path(__file__).resolve().parents[1] / "config_federado.json"
        self.original = source.read_bytes()
        self.base = json.loads(self.original)
        self.config.write_bytes(self.original)
        self.output = self.folder / "experiments"
        self.stdout = io.StringIO()
        self.addCleanup(patch.stopall)
        patch("sys.stdout", self.stdout).start()
        patch("sys.stderr", io.StringIO()).start()
        self.trainer = patch.object(experiment.subprocess, "run", side_effect=self.fake_train).start()
        self.launched = []

    def main(self, *options):
        runner.main(["--config", str(self.config), "--output", str(self.output), *options])

    def fake_train(self, command, *, cwd, env, check):
        config = json.loads(Path(command[-1]).read_text())
        self.assertEqual(config["data"], str(self.config.parent / self.base["data"]))
        self.assertEqual(config["seed"], int(env["PYTHONHASHSEED"]))
        self.assertEqual(config["robustness"], self.base["robustness"])
        output = Path(config["output"])
        self.assertFalse(output.exists(), "Uma tentativa reutilizou dados anteriores")
        self.launched.append(output)
        rank = experiment_seeds(10, 42).index(config["seed"])
        clean = {"accuracy": 0.8 + rank * 0.01, "f1_macro": 0.7 + rank * 0.01,
                 "balanced_accuracy": 0.75 + rank * 0.01, "loss": 0.3}
        metric = {f"test_{name}": value for name, value in clean.items()}
        if config["robustness"]["enabled"]:
            if config["dataset"] == "cifar10":
                conditions = []
                for corruption in dados.CIFAR10C_CORRUPTIONS:
                    for severity in range(1, 6):
                        drop = (len(conditions) + 1) * (rank + 1) / 1000
                        conditions.append({"corruption": corruption, "severity": severity,
                            "loss": clean["loss"] + drop,
                            **{name: clean[name] - drop for name in runner.REPORT_METRICS},
                            **{f"{name}_drop": drop for name in runner.REPORT_METRICS}, "loss_increase": drop})
                metric["robustness"] = {"dataset": "cifar10c", "conditions": conditions}
            else:
                metric["robustness"] = {"noise": "gaussian", "noise_seed": config["robustness"]["noise_seed"],
                    "conditions": [{"sigma": sigma,
                                    **{name: value - sigma * (rank + 1) * 0.05
                                       for name, value in clean.items()}}
                                   for sigma in config["robustness"]["sigmas"]]}
        run = output / "signature" / "runs" / "fake"
        atomic_json(run / "metric.json", metric)
        atomic_json(run / "history.json", [{"round": config["rounds"], "status": "completed"}])
        (run / "classifier.pt").write_bytes(b"ficticio, nenhum treinamento")

    def summaries(self):
        return sorted(self.output.glob("*/*/summary.json"))

    def test_initial_plan_preserves_config_seeds_and_all_artifacts(self):
        self.main()
        self.assertEqual(self.trainer.call_count, 70)
        self.assertEqual(len(set(self.launched)), 70)
        self.assertEqual(self.config.read_bytes(), self.original)
        scenarios = runner.build_scenarios(["iid", "dirichlet"], [0.5], [3, 5, 8])
        self.assertEqual([s.name for s in scenarios], [
            "iid_epsilon_3", "iid_epsilon_5", "iid_epsilon_8", "alpha_05_no_dp",
            "alpha_05_epsilon_3", "alpha_05_epsilon_5", "alpha_05_epsilon_8"])
        for scenario in scenarios:
            folder = self.output / scenario.name
            expected = copy.deepcopy(self.base)
            expected.update(partition=scenario.partition, output=str(folder))
            if scenario.alpha is not None:
                expected["alpha"] = scenario.alpha
            expected["generator"]["dp"]["enabled"] = scenario.epsilon is not None
            if scenario.epsilon is not None:
                expected["generator"]["dp"]["epsilon"] = scenario.epsilon
            self.assertEqual(json.loads((folder / "config.json").read_text()), expected)
        self.assertEqual(len(self.summaries()), 7)
        for path in self.summaries():
            summary = json.loads(path.read_text())
            self.assertEqual(summary["seeds"], [478163327, 107420369, 1181241943, 1051802512,
                958682846, 599310825, 440213415, 373399426, 1812140441, 136505587])
            self.assertEqual(summary["completed_runs"], 10)
            self.assertEqual(summary["statistics"]["clean"]["accuracy"]["n"], 10)
        with (self.output / "consolidated_results.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 28)

    def test_csv_computes_sample_deviation_of_paired_drops(self):
        self.main("--partitions", "iid", "--epsilons", "3")
        with (self.output / "consolidated_results.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        corrupted = next(row for row in rows if float(row["sigma"]) == 0.28)
        drops = [0.28 * (index + 1) * 0.05 for index in range(10)]
        for metric in runner.REPORT_METRICS:
            self.assertAlmostEqual(float(corrupted[f"{metric}_drop_mean"]), statistics.mean(drops))
            self.assertAlmostEqual(float(corrupted[f"{metric}_drop_std"]), statistics.stdev(drops))
        clean = rows[0]
        self.assertEqual(float(clean["accuracy_drop_mean"]), 0)
        self.assertEqual(float(clean["accuracy_drop_std"]), 0)
        self.assertEqual(clean["alpha"], "")

    def test_dry_run_has_no_side_effects(self):
        self.main("--dry-run")
        self.trainer.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(self.config.read_bytes(), self.original)
        self.assertIn("Cenários: 7", self.stdout.getvalue())
        self.assertIn("70 treinamentos pendentes", self.stdout.getvalue())

    def test_cifar10c_scenarios_consolidate_all_conditions_and_paired_overall(self):
        self.base.update(dataset="cifar10", size=32)
        atomic_json(self.config, self.base)
        configured = self.config.read_bytes()
        self.main("--runs", "2")
        self.assertEqual(self.trainer.call_count, 14)
        self.assertEqual(len(self.summaries()), 7)
        accuracies = [0.8 - 0.038, 0.81 - 0.076]
        drops = [0.038, 0.076]
        for path in self.summaries():
            summary = json.loads(path.read_text())
            self.assertEqual(summary["completed_runs"], 2)
            robustness = summary["statistics"]["robustness"]
            self.assertEqual(robustness["dataset"], "cifar10c")
            self.assertEqual(len(robustness["conditions"]), 75)
            overall = robustness["overall"]
            self.assertEqual(overall["accuracy"]["n"], 2)
            self.assertAlmostEqual(overall["accuracy"]["mean"], statistics.mean(accuracies))
            self.assertAlmostEqual(overall["accuracy_drop"]["std"], statistics.stdev(drops))
        with (self.output / "consolidated_results.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 7 * 77)
        self.assertEqual(sum(row["evaluation"] == "cifar10c" for row in rows), 7 * 75)
        for row in rows:
            self.assertEqual(row["sigma"], "")
            if row["evaluation"] == "cifar10c_overall":
                self.assertEqual(row["completed_runs"], "2")
                self.assertAlmostEqual(float(row["accuracy_mean"]), statistics.mean(accuracies))
                self.assertAlmostEqual(float(row["accuracy_std"]), statistics.stdev(accuracies))
                self.assertAlmostEqual(float(row["accuracy_drop_mean"]), statistics.mean(drops))
                self.assertAlmostEqual(float(row["accuracy_drop_std"]), statistics.stdev(drops))
        self.assertEqual(self.config.read_bytes(), configured)
        self.trainer.reset_mock()
        self.main("--runs", "2", "--resume")
        self.trainer.assert_not_called()

    def test_options_alphas_no_dp_and_exclusions(self):
        scenarios = runner.build_scenarios(["iid", "dirichlet"], [1.0, 0.5, 0.1], [3, 5, 8], True,
                                           ["iid_no_dp", "alpha_1_epsilon_5"])
        self.assertEqual(len(scenarios), 14)
        self.assertIn("alpha_01_no_dp", [s.name for s in scenarios])
        self.assertEqual(len(runner.build_scenarios(["dirichlet"], [0.5], [3, 5, 8], False)), 3)
        self.assertEqual(len(runner.build_scenarios(["iid"], [0.5], [], True)), 1)
        with self.assertRaisesRegex(ValueError, "desconhecidos"):
            runner.build_scenarios(["iid"], [0.5], [3], exclude=["typo"])

    def test_resume_only_pending_seeds_with_fresh_outputs(self):
        def interrupt(command, **kwargs):
            if len(self.launched) == 1:
                config = json.loads(Path(command[-1]).read_text())
                output = Path(config["output"])
                output.mkdir(parents=True)
                (output / "synthetic.partial").write_bytes(b"dados incompletos")
                raise subprocess.CalledProcessError(7, command)
            self.fake_train(command, **kwargs)
        self.trainer.side_effect = interrupt
        with self.assertRaises(subprocess.CalledProcessError):
            self.main()
        path = self.summaries()[0]
        summary = json.loads(path.read_text())
        self.assertEqual(summary["completed_runs"], 1)
        old_record = summary["runs"][1]
        self.trainer.reset_mock(side_effect=True)
        self.trainer.side_effect = self.fake_train
        self.main("--resume")
        self.assertEqual(self.trainer.call_count, 69)
        updated = json.loads(path.read_text())
        self.assertEqual(updated["completed_runs"], 10)
        retried = updated["runs"][1]
        self.assertNotEqual(retried["output"], old_record["output"])
        self.trainer.reset_mock()
        self.main("--resume")
        self.trainer.assert_not_called()

    def test_resume_uses_only_completions_registered_in_summary(self):
        options = ("--partitions", "iid", "--epsilons", "3", "--runs", "2")
        self.main(*options)
        path = self.summaries()[0]
        summary = json.loads(path.read_text())
        summary["runs"][-1].pop("metric")
        summary["runs"][-1].pop("run_dir")
        summary["completed_runs"] = 1
        atomic_json(path, summary)
        self.trainer.reset_mock()
        self.main(*options, "--resume", "--dry-run")
        self.assertIn("1 treinamentos pendentes", self.stdout.getvalue())
        self.assertEqual(json.loads(path.read_text())["completed_runs"], 1, "dry-run gravou o resumo")
        self.main(*options, "--resume")
        self.trainer.assert_called_once()
        self.assertEqual(json.loads(path.read_text())["completed_runs"], 2)

    def test_incompatible_config_seeds_or_runs_rejected_before_any_launch(self):
        self.main("--partitions", "iid", "--epsilons", "5", "--runs", "2")
        self.trainer.reset_mock()
        for options in [("--runs", "3"), ("--runs", "2", "--base-seed", "43")]:
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.main("--resume", *options)
        changed = copy.deepcopy(self.base)
        changed["rounds"] += 1
        atomic_json(self.config, changed)
        with self.assertRaises(SystemExit):
            self.main("--resume", "--runs", "2")
        self.trainer.assert_not_called()
        self.assertFalse((self.output / "iid_epsilon_3").exists())

    def test_new_invocation_reruns_with_updated_config_and_csv_keeps_excluded_results(self):
        options = ("--partitions", "iid", "--epsilons", "3", "5", "--runs", "1")
        self.main(*options)
        self.base["classifier_lr"] *= 2
        atomic_json(self.config, self.base)
        self.trainer.reset_mock()
        self.main(*options)
        self.assertEqual(self.trainer.call_count, 2)
        self.assertEqual(len(self.summaries()), 4)
        for name in ("iid_epsilon_3", "iid_epsilon_5"):
            config = json.loads((runner.latest_group(self.output / name) / "config.json").read_text())
            self.assertEqual(config["classifier_lr"], self.base["classifier_lr"])
        self.trainer.reset_mock()
        self.main(*options, "--resume", "--exclude", "iid_epsilon_3")
        self.trainer.assert_not_called()
        with (self.output / "consolidated_results.csv").open() as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 8)

    def test_resume_without_summary_starts_new_group(self):
        scenario = runner.build_scenarios(["iid"], [0.5], [3])[0]
        folder = self.output / scenario.name
        config = scenario.config(self.base, folder)
        atomic_json(folder / "config.json", config)
        group = folder / "20260101T000000000000Z"
        atomic_json(group / "config.json", resolve_config(config, self.config.parent))
        self.main("--resume", "--partitions", "iid", "--epsilons", "3", "--runs", "2")
        self.assertEqual(self.trainer.call_count, 2)
        self.assertFalse((group / "summary.json").exists())
        self.assertEqual(json.loads(self.summaries()[0].read_text())["completed_runs"], 2)

    def test_nonfinite_metrics_stop_execution_with_clear_error(self):
        def invalid_metric(command, **kwargs):
            self.fake_train(command, **kwargs)
            if len(self.launched) == 2:
                path = self.launched[-1] / "signature" / "runs" / "fake" / "metric.json"
                metric = json.loads(path.read_text())
                metric["test_loss"] = float("nan")
                atomic_json(path, metric)
        self.trainer.side_effect = invalid_metric
        with self.assertRaisesRegex(ValueError, "Métricas não finitas"):
            self.main("--partitions", "iid", "--epsilons", "3", "--runs", "3")
        self.assertEqual(self.trainer.call_count, 2)

    def test_no_robustness_and_single_run_statistics(self):
        self.base["robustness"]["enabled"] = False
        atomic_json(self.config, self.base)
        self.main("--partitions", "dirichlet", "--epsilons", "--runs", "1")
        with (self.output / "consolidated_results.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["epsilon"], "")
        self.assertEqual(rows[0]["accuracy_std"], "")
        self.assertEqual(rows[0]["accuracy_drop_std"], "")


if __name__ == "__main__":
    unittest.main()
