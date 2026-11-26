"""Orquestração em processos reais, sem GPU, Flower ou download de dados."""
import io
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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

if __name__ == "__main__":
    unittest.main()
