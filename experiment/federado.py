"""Execute FedAvg com dados reais ou sintéticos locais, conforme a configuração."""
import argparse
from datetime import datetime, timezone
from math import ceil
from pathlib import Path

import torch

from federado_dados import load_config, experiment_dir
from federado_gerador import device_for

import dados
from client import make_client_app
from server import make_server_app
from flwr.simulation import run_simulation
from artefatos import atomic_json, print_run_config

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().with_name("config_federado.json"))
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    cfg = load_config(config_path)
    print_run_config(cfg)
    parallel = cfg.get("max_parallel_clients", 1)
    if isinstance(parallel, bool) or not isinstance(parallel, int) or parallel < 1:
        raise ValueError("max_parallel_clients deve ser um inteiro positivo")
    if cfg["client_cpus"] <= 0:
        raise ValueError("client_cpus deve ser positivo para limitar o paralelismo")
    parallel = min(parallel, cfg["num_clients"])
    client_cpus = max(1, cfg["client_cpus"])
    device = device_for(cfg)
    print(f"Configuração: {config_path}", flush=True)
    print(f"Dados de treino: {'sintéticos' if cfg['use_synthetic'] else 'reais (sem geração)'}", flush=True)
    print(f"Entrada do classificador: {cfg['input_space']}", flush=True)
    print(f"Agregação: {cfg['aggregation']}", flush=True)
    print(f"Dispositivo: {device}; GPUs Ray por cliente: {cfg['client_gpus']}", flush=True)
    print(f"Simulação: até {parallel} cliente(s) simultâneo(s).", flush=True)
    print(f"Diretório de saída: {cfg['output']}", flush=True)
    if device.startswith("cuda"):
        if cfg["client_gpus"] <= 0:
            raise ValueError("Treino em CUDA requer client_gpus positivo para os workers Ray")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA solicitada, mas nenhuma GPU está disponível. Confira a GPU atribuída ao job.")
        print(f"GPU disponível no processo principal: {torch.cuda.get_device_name(device)}", flush=True)
    elif device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("GPU Apple/MPS solicitada, mas indisponível neste ambiente PyTorch/macOS.")
        if cfg["client_gpus"] != 0:
            raise ValueError("Para MPS, use client_gpus=0; o dispositivo Apple é selecionado por device=mps.")
        print("GPU Apple via MPS disponível no processo principal.", flush=True)
    root = experiment_dir(cfg)

    # Metadados definem a saída do classificador antes da preparação dos clientes.
    metadata = dados.metadados(cfg["dataset"], cfg["data"])
    classes = int(metadata["n_classes"])
    channels = int(metadata["n_channels"])
    if cfg["input_space"] == "embeddings":
        from federado_modelo import classifier_spec
        spec = classifier_spec(cfg, channels, classes)
        print(f"MLP: {[spec['input_dim'], *spec['hidden_dims'], classes]}, "
              f"dropout {spec['dropout']}; backbone congelado {spec['backbone']}", flush=True)
    #cria diretório para essa execução 
    run_dir = root / "runs" / f"{cfg['aggregation']}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    run_dir.mkdir(parents=True)
    atomic_json(run_dir / "config.json", cfg)

    if cfg["use_synthetic"] or cfg["input_space"] == "embeddings":
        import extrator

        # Prepara o cache do backbone para evitar downloads paralelos nos workers.
        print(f"Preparando backbone {cfg['generator']['backbone']} no cache do PyTorch...", flush=True)
        backbone = extrator.construir(cfg["generator"]["backbone"], cfg["data"], "cpu")
        del backbone

    # Limita o pool de atores para controlar o uso de RAM pelos clientes.
    run_simulation(server_app=make_server_app(cfg, root, channels, classes, run_dir),
        client_app=make_client_app(cfg, root, channels, classes, state_dir=run_dir), num_supernodes=cfg["num_clients"],
        backend_config={"init_args": {"num_cpus": ceil(parallel * client_cpus)},
                        "client_resources": {"num_cpus": client_cpus, "num_gpus": cfg["client_gpus"]}})
    if not (run_dir / "classifier.pt").exists():
        raise RuntimeError(f"Simulação sem checkpoint final válido. Consulte {run_dir / 'history.json'}")
    print(f"Resultados: {run_dir}")


if __name__ == "__main__":
    main()
