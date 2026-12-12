"""Repete o treinamento federado em processos separados e resume as métricas finais."""
import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys

from artefatos import atomic_json

TRAINING_SCRIPT = Path(__file__).resolve().with_name("federado.py")
METRICS = ("loss", "accuracy", "balanced_accuracy", "f1_macro")


def summarize(records):
    """Desvio padrão amostral (ddof=1); uma única execução ainda não tem desvio."""
    completed = [row["metric"] for row in records if "metric" in row]
    if not completed:
        return {}

    def stats(values):
        if any(not math.isfinite(value) for value in values):
            raise ValueError("Métricas não finitas no resumo do experimento")
        return {"values": values, "mean": statistics.mean(values),
                "std": statistics.stdev(values) if len(values) > 1 else None,
                "n": len(values)}

    result = {"clean": {name: stats([row[f"test_{name}"] for row in completed])
                        for name in METRICS}}
    if "robustness" in completed[0]:
        first = completed[0]["robustness"]
        cifar10c = first.get("dataset") == "cifar10c"
        condition_keys = ("corruption", "severity") if cifar10c else ("sigma",)
        names = METRICS
        if cifar10c:
            names += ("accuracy_drop", "balanced_accuracy_drop", "f1_macro_drop", "loss_increase")
        result["robustness"] = {
            **{key: value for key, value in first.items() if key != "conditions"},
            "conditions": [{**{key: condition[key] for key in condition_keys},
                **{name: stats([row["robustness"]["conditions"][i][name] for row in completed])
                   for name in names}}
                for i, condition in enumerate(first["conditions"])]}
        if cifar10c:
            # Cada seed contribui com uma média das 75 condições; n continua sendo o número de seeds.
            result["robustness"]["overall"] = {
                name: stats([statistics.mean(condition[name] for condition in row["robustness"]["conditions"])
                             for row in completed]) for name in names}
    return result


def run_experiment(config_path, runs=5, output=None, base_seed=None, *, resume_state=None,
                   config_base_dir=None, on_progress=None):
    """resume_state contém (grupo, registros) já validados pelo orquestrador."""
    if runs < 1:
        raise ValueError("--runs deve ser positivo")
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text())
    base_seed = cfg["seed"] if base_seed is None else base_seed
    if cfg.get("limit_eval", 0) != 0:
        raise ValueError("Use limit_eval=0 para manter o teste oficial completo nas repetições")
    base_dir = config_path.parent if config_base_dir is None else Path(config_base_dir)
    # Caminhos relativos continuam referindo-se ao JSON original, não às cópias.
    for key in ("data", "output"):
        cfg[key] = str((base_dir / cfg[key]).resolve())
    options = cfg.setdefault("robustness", {})
    # Congela o default antes de mudar cfg.seed em cada repetição.
    options.setdefault("noise_seed", cfg["seed"])
    seeds = random.Random(base_seed).sample(range(2**31), runs)
    if resume_state is not None:
        from experiment_resume import prepare_run
        group, records = resume_state
    else:
        destination = Path(output).resolve() if output is not None else Path(cfg["output"]) / "experiments"
        group = destination / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        group.mkdir(parents=True)
        atomic_json(group / "config.json", cfg)
        records = []
        for seed in seeds:
            folder = group / f"seed_{seed}"
            effective = copy.deepcopy(cfg)
            effective.update(seed=seed, output=str(folder / "output"))
            atomic_json(folder / "config.json", effective)
            records.append({"seed": seed, "config": str(folder / "config.json"),
                            "output": effective["output"]})

    def save_summary():
        atomic_json(group / "summary.json", {
            "base_seed": base_seed, "seeds": seeds,
            "requested_runs": runs,
            "completed_runs": sum("metric" in row for row in records),
            "std_ddof": 1, "runs": records, "statistics": summarize(records)})
        if on_progress is not None:
            on_progress(group)

    save_summary()
    print(f"Experimento: {group}\nSeeds: {seeds}", flush=True)
    for i, record in enumerate(records, 1):
        if resume_state is not None:
            if not prepare_run(group, record, cfg):
                continue
            save_summary()
        print(f"\nTreinamento {i}/{runs}, seed {record['seed']}", flush=True)
        # Cada saída é nova: não reutiliza geradores nem dados sintéticos de outra execução.
        subprocess.run([sys.executable, "-u", str(TRAINING_SCRIPT), "--config", record["config"]],
            cwd=TRAINING_SCRIPT.parent,
            env={**os.environ, "PYTHONHASHSEED": str(record["seed"])}, check=True)
        metric_path = next(Path(record["output"]).glob("*/runs/*/metric.json"))
        record.update(run_dir=str(metric_path.parent), metric=json.loads(metric_path.read_text()))
        save_summary()
    print(f"Concluídos: {runs}/{runs}. Resumo: {group / 'summary.json'}", flush=True)
    return group


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().with_name("config_federado.json"))
    parser.add_argument("--runs", type=int, default=5, help="Quantidade de treinamentos (padrão: 5)")
    parser.add_argument("--base-seed", type=int, help="Seed para sortear as seeds das execuções")
    parser.add_argument("--output", type=Path, help="Pasta dos experimentos (cada chamada cria uma subpasta)")
    args = parser.parse_args(argv)
    run_experiment(args.config, args.runs, args.output, args.base_seed)


if __name__ == "__main__":
    sys.exit(main())
