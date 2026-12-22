"""Automatiza cenários federados sequenciais, com retomada e relatório CSV."""
import argparse
import copy
import csv
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import statistics
import sys

from artefatos import atomic_json, atomic_write, print_run_config
from experiment import run_experiment, summarize
from experiment_resume import experiment_seeds, load_resume_state, resolve_config


REPORT_METRICS = ("accuracy", "f1_macro", "balanced_accuracy")
CSV_COLUMNS = ["dataset", "partition", "alpha", "dp_enabled", "epsilon", "sigma",
               "completed_runs"] + [
    f"{metric}{suffix}_{stat}"
    for suffix in ("", "_drop") for metric in REPORT_METRICS for stat in ("mean", "std")
]


def number_label(value):
    text = format(value, ".15g")
    return text.replace(".", "", 1) if text.startswith("0.") else text.replace(".", "p")


@dataclass(frozen=True)
class Scenario:
    partition: str
    alpha: float | None
    epsilon: float | None

    @property
    def name(self):
        distribution = "iid" if self.partition == "iid" else f"alpha_{number_label(self.alpha)}"
        privacy = "no_dp" if self.epsilon is None else f"epsilon_{number_label(self.epsilon)}"
        return f"{distribution}_{privacy}"

    def config(self, base, output):
        config = copy.deepcopy(base)
        config["partition"] = self.partition
        if self.alpha is not None:
            config["alpha"] = self.alpha
        config["generator"]["dp"]["enabled"] = self.epsilon is not None
        if self.epsilon is not None:
            config["generator"]["dp"]["epsilon"] = self.epsilon
        config["output"] = str(output)
        return config


def build_scenarios(partitions, alphas, epsilons, include_no_dp=None, exclude=()):
    scenarios = []
    for partition in dict.fromkeys(partitions):
        for alpha in dict.fromkeys(alphas if partition == "dirichlet" else [None]):
            # O plano inicial inclui sem DP apenas para Dirichlet.
            no_dp = include_no_dp if include_no_dp is not None else partition == "dirichlet"
            budgets = ([None] if no_dp else []) + list(dict.fromkeys(epsilons))
            scenarios.extend(Scenario(partition, alpha, epsilon) for epsilon in budgets)
    unknown = set(exclude) - {scenario.name for scenario in scenarios}
    if unknown:
        raise ValueError(f"Cenários de --exclude desconhecidos: {', '.join(sorted(unknown))}")
    scenarios = [scenario for scenario in scenarios if scenario.name not in exclude]
    if not scenarios:
        raise ValueError("Nenhum cenário selecionado")
    if len({scenario.name for scenario in scenarios}) != len(scenarios):
        raise ValueError("Valores numéricos geraram nomes de cenário iguais")
    return scenarios


def latest_group(folder):
    groups = sorted(path for path in folder.glob("*") if path.is_dir())
    return groups[-1] if groups else None


def inspect_scenario(folder, config, config_base_dir, runs, base_seed, resume):
    """Valida a retomada uma vez; sem resumo, inicia um grupo novo."""
    group = latest_group(folder) if resume else None
    if group is None or not (group / "summary.json").is_file():
        return None, []
    records = load_resume_state(group, resolve_config(config, config_base_dir), runs, base_seed)
    return group, records


def consolidated_rows(config, records):
    completed = [record["metric"] for record in records if "metric" in record]
    dp = config["generator"]["dp"]
    base_row = {"dataset": config["dataset"], "partition": config["partition"],
                "alpha": config["alpha"] if config["partition"] == "dirichlet" else None,
                "dp_enabled": dp["enabled"], "epsilon": dp["epsilon"] if dp["enabled"] else None,
                "completed_runs": len(completed)}
    if config["dataset"] in ("cifar10", "tissuemnist"):
        benchmark = f"{config['dataset']}c"
        if not completed:
            return
        summary = summarize(records)
        clean = {**summary["clean"],
                 **{f"{name}_drop": {"mean": 0.0, "std": 0.0 if len(completed) > 1 else None}
                    for name in REPORT_METRICS}}
        evaluations = [({"evaluation": "clean"}, clean)]
        if "robustness" in summary:
            evaluations += [({"evaluation": benchmark, "corruption": condition["corruption"],
                              "severity": condition["severity"]}, condition)
                             for condition in summary["robustness"]["conditions"]]
            evaluations.append(({"evaluation": f"{benchmark}_overall"}, summary["robustness"]["overall"]))
        for condition, scores in evaluations:
            row = {**base_row, "sigma": None, **condition}
            for name in REPORT_METRICS:
                for suffix in ("", "_drop"):
                    metric_stats = scores[f"{name}{suffix}"]
                    for stat in ("mean", "std"):
                        row[f"{name}{suffix}_{stat}"] = metric_stats[stat]
            yield row
        return
    options = config.get("robustness", {})
    sigmas = [0.0]
    if options.get("enabled", False):
        sigmas += [sigma for sigma in options.get("sigmas", [0.0, 0.08, 0.16, 0.28]) if sigma != 0]
    for sigma in sigmas:
        row = {**base_row, "sigma": sigma}
        for name in REPORT_METRICS:
            clean = [metric[f"test_{name}"] for metric in completed]
            values = clean if sigma == 0 else [
                next(condition[name] for condition in metric["robustness"]["conditions"]
                     if condition["sigma"] == sigma) for metric in completed
            ]
            # Pareia cada condição com a mesma seed, antes de resumir as quedas.
            drops = [baseline - value for baseline, value in zip(clean, values)]
            for suffix, samples in (("", values), ("_drop", drops)):
                row[f"{name}{suffix}_mean"] = statistics.mean(samples) if samples else None
                row[f"{name}{suffix}_std"] = statistics.stdev(samples) if len(samples) > 1 else None
        yield row


def write_consolidated(destination):
    """Inclui também cenários anteriores excluídos da seleção desta chamada."""
    rows = []
    for folder in sorted(destination.iterdir()):
        if not folder.is_dir() or not (folder / "config.json").is_file():
            continue
        config = json.loads((folder / "config.json").read_text())
        group = latest_group(folder)
        records = []
        if group is not None and (group / "summary.json").is_file():
            summary = json.loads((group / "summary.json").read_text())
            records = summary["runs"]
        rows.extend(consolidated_rows(config, records))
    buffer = io.StringIO(newline="")
    columns = CSV_COLUMNS.copy()
    if any("evaluation" in row for row in rows):
        columns.extend(["evaluation", "corruption", "severity"])
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(destination / "consolidated_results.csv",
                 lambda fh: fh.write(buffer.getvalue().encode("utf-8")))


def positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("Informe um número finito positivo")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().with_name("config_federado.json"))
    parser.add_argument("--runs", type=int, default=10, help="Execuções por cenário (padrão: 10)")
    parser.add_argument("--base-seed", type=int, default=42, help="Base das seeds pareadas (padrão: 42)")
    parser.add_argument("--output", type=Path, default=Path("experiments"))
    parser.add_argument("--partitions", nargs="+", choices=("iid", "dirichlet"),
                        default=["iid", "dirichlet"])
    parser.add_argument("--alphas", nargs="+", type=positive_float, default=[0.5],
                        help="Alphas Dirichlet, por exemplo 1.0 0.5 0.1 (padrão: 0.5)")
    parser.add_argument("--epsilons", nargs="*", type=positive_float, default=[3.0, 5.0, 8.0],
                        help="Orçamentos DP (padrão: 3 5 8); vazio seleciona somente sem DP")
    parser.add_argument("--include-no-dp", action=argparse.BooleanOptionalAction, default=None,
                        help="Incluir sem DP; sem esta opção inclui apenas Dirichlet; "
                             "--no-include-no-dp exclui todos os cenários sem DP")
    parser.add_argument("--exclude", nargs="+", action="extend", default=[], metavar="SCENARIO",
                        help="Nomes a ignorar, por exemplo iid_epsilon_5 alpha_05_no_dp")
    parser.add_argument("--resume", action="store_true", help="Retomar o grupo mais recente de cada cenário")
    parser.add_argument("--dry-run", action="store_true", help="Mostrar e validar o plano sem gravar ou treinar")
    args = parser.parse_args(argv)
    try:
        seeds = experiment_seeds(args.runs, args.base_seed)
        base_path = args.config.resolve()
        base = json.loads(base_path.read_text(encoding="utf-8"))
        resolve_config(base, base_path.parent)
        scenarios = build_scenarios(args.partitions, args.alphas, args.epsilons,
                                    args.include_no_dp, args.exclude)
        destination = args.output.resolve()
        plan = []
        for scenario in scenarios:
            folder = destination / scenario.name
            config = scenario.config(base, folder)
            group, records = inspect_scenario(folder, config, base_path.parent,
                                              args.runs, args.base_seed, args.resume)
            completed = sum("metric" in record for record in records)
            resume_state = (group, records) if group is not None else None
            plan.append((scenario, folder, config, resume_state, completed))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    print_run_config(plan[0][2])
    print(f"Cenários: {len(plan)}; execuções por cenário: {args.runs}; base seed: {args.base_seed}")
    print(f"Seeds (mesma ordem em todos os cenários): {seeds}")
    for scenario, folder, _, _, completed in plan:
        print(f"  {scenario.name}: {completed} concluídas, {args.runs - completed} pendentes -> {folder}")
    pending = sum(args.runs - completed for _, _, _, _, completed in plan)
    print(f"Total: {args.runs * len(plan)} execuções; {pending} treinamentos pendentes.", flush=True)
    if args.dry_run:
        print("Dry-run concluído: nenhum arquivo gravado e nenhum treinamento iniciado.")
        return

    for scenario, folder, config, resume_state, _ in plan:
        config_path = folder / "config.json"
        atomic_json(config_path, config)
        print(f"\nCenário: {scenario.name}", flush=True)
        run_experiment(config_path, runs=args.runs, output=folder, base_seed=args.base_seed,
                       resume_state=resume_state, config_base_dir=base_path.parent,
                       on_progress=lambda _: write_consolidated(destination))
    print(f"Resultados consolidados: {destination / 'consolidated_results.csv'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
