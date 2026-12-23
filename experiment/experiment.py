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
import tempfile

from artefatos import atomic_json, print_run_config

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
        official = first.get("dataset") in ("cifar10c", "tissuemnistc")
        condition_keys = ("corruption", "severity") if official else ("sigma",)
        names = METRICS
        if official:
            names += ("accuracy_drop", "balanced_accuracy_drop", "f1_macro_drop", "loss_increase")
        result["robustness"] = {
            **{key: value for key, value in first.items() if key != "conditions"},
            "conditions": [{**{key: condition[key] for key in condition_keys},
                **{name: stats([row["robustness"]["conditions"][i][name] for row in completed])
                   for name in names}}
                for i, condition in enumerate(first["conditions"])]}
        if official:
            # Cada seed contribui com a média das condições; n é o número de seeds.
            result["robustness"]["overall"] = {
                name: stats([statistics.mean(condition[name] for condition in row["robustness"]["conditions"])
                             for row in completed]) for name in names}
    return result


def cleanup_caches(run_output):
    """Remove caches pesados (.npz) após a seed concluir, preservando métricas e checkpoints."""
    for npz_file in Path(run_output).rglob("*.npz"):
        try:
            npz_file.unlink()
        except OSError:
            pass


def flat_metrics(stats):
    """Formata métricas principais em dicionário plano para /output/metrics.json do Flautim."""
    if not stats or "clean" not in stats:
        return {}
    out = {}
    for name in METRICS:
        out[f"clean_{name}"] = round(stats["clean"][name]["mean"], 6)
        if stats["clean"][name]["std"] is not None:
            out[f"clean_{name}_std"] = round(stats["clean"][name]["std"], 6)
    if "robustness" in stats:
        robustness = stats["robustness"]
        for cond in robustness["conditions"]:
            tag = (f"{cond['corruption']}_severity_{cond['severity']}" if "corruption" in cond else
                   f"sigma_{cond['sigma']:g}")
            for name in METRICS:
                out[f"{tag}_{name}"] = round(cond[name]["mean"], 6)
                if cond[name]["std"] is not None:
                    out[f"{tag}_{name}_std"] = round(cond[name]["std"], 6)
        for name, metric in robustness.get("overall", {}).items():
            out[f"{robustness['dataset']}_overall_{name}"] = round(metric["mean"], 6)
            out[f"overall_{name}"] = round(metric["mean"], 6)
            if metric["std"] is not None:
                out[f"{robustness['dataset']}_overall_{name}_std"] = round(metric["std"], 6)
                out[f"overall_{name}_std"] = round(metric["std"], 6)
    return out


def format_summary_table(stats, aggregation=None):
    """Monta tabela legível (média +/- std) para aparecer direto nos logs."""
    if not stats or "clean" not in stats:
        return ""

    def fmt(entry, pct=True):
        scale = 100.0 if pct else 1.0
        mean = entry["mean"] * scale
        if entry["std"] is None:
            return f"{mean:.2f}%" if pct else f"{mean:.4f}"
        std = entry["std"] * scale
        return f"{mean:.2f} +/- {std:.2f}%" if pct else f"{mean:.4f} +/- {std:.4f}"

    tag = f" [{aggregation}]" if aggregation else ""
    lines = ["", f"=== RESUMO FINAL{tag} (media +/- std) ==="]
    header = f"{'Condicao':<14} | {'Loss':<17} | {'Accuracy':<17} | {'Bal. Accuracy':<17} | {'F1-Macro':<17}"
    lines.append(header)
    lines.append("-" * len(header))
    rows = [("clean", stats["clean"])]
    if "robustness" in stats:
        robustness = stats["robustness"]
        if "dataset" in robustness:
            rows += [(f"{c['corruption']}/{c['severity']}", c) for c in robustness["conditions"]]
            rows.append((f"{robustness['dataset']}_all", robustness["overall"]))
        else:
            rows = [(f"sigma={c['sigma']:.2f}", c) for c in robustness["conditions"]]
    for label, row in rows:
        lines.append(
            f"{label:<14} | {fmt(row['loss'], pct=False):<17} | "
            f"{fmt(row['accuracy']):<17} | {fmt(row['balanced_accuracy']):<17} | "
            f"{fmt(row['f1_macro']):<17}"
        )
    lines.append("=" * len(header))
    return "\n".join(lines)


def run_experiment(config_path, runs=5, output=None, base_seed=None, *, resume_state=None,
                   config_base_dir=None, on_progress=None):
    """resume_state contém (grupo, registros) já validados pelo orquestrador."""
    if runs < 1:
        raise ValueError("--runs deve ser positivo")
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text())
    print_run_config(cfg)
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
    aggregation = cfg.get("aggregation", "fedavg")
    if resume_state is not None:
        from experiment_resume import prepare_run
        group, records = resume_state
        destination = group.parent
    else:
        destination = Path(output).resolve() if output is not None else Path(cfg["output"]) / "experiments"
        group = destination / f"{aggregation}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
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
        stats = summarize(records)
        atomic_json(group / "summary.json", {
            "aggregation": aggregation,
            "base_seed": base_seed, "seeds": seeds,
            "requested_runs": runs,
            "completed_runs": sum("metric" in row for row in records),
            "std_ddof": 1, "runs": records, "statistics": stats})
        flat = flat_metrics(stats)
        if flat:
            atomic_json(destination / "metrics.json", flat)
        if on_progress is not None:
            on_progress(group)
        return stats

    stats = save_summary()
    cache_dir = os.environ.get("MEDMNIST_CACHE_DIR") or str(Path(tempfile.gettempdir()) / "medmnist_cache")
    print(f"Experimento: {group}\nAgregação: {aggregation}\nSeeds: {seeds}", flush=True)
    for i, record in enumerate(records, 1):
        if resume_state is not None:
            if not prepare_run(group, record, cfg):
                continue
            stats = save_summary()
        print(f"\nTreinamento {i}/{runs}, seed {record['seed']}", flush=True)
        # Cada saída é nova: não reutiliza geradores nem dados sintéticos de outra execução.
        subprocess.run([sys.executable, "-u", str(TRAINING_SCRIPT), "--config", record["config"]],
            cwd=TRAINING_SCRIPT.parent,
            env={**os.environ, "PYTHONHASHSEED": str(record["seed"]), "MEDMNIST_CACHE_DIR": cache_dir}, check=True)
        metric_path = next(Path(record["output"]).glob("*/runs/*/metric.json"))
        record.update(run_dir=str(metric_path.parent), metric=json.loads(metric_path.read_text()))
        cleanup_caches(record["output"])
        stats = save_summary()
    table = format_summary_table(stats, aggregation=aggregation)
    if table:
        print(table, flush=True)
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
