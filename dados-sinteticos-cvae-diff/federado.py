"""Execute Flower; cada cliente prepara seu próprio gerador e cache."""
from datetime import datetime, timezone
from math import ceil
from pathlib import Path

import torch

from federado_dados import load_config, experiment_dir
from federado_gerador import device_for

import dados
import extrator
from client import make_client_app
from server import make_server_app
from flwr.simulation import run_simulation
from artefatos import atomic_json

def main():
    config_path = Path(__file__).resolve().with_name("config_federado.json")
    cfg = load_config(config_path)
    parallel = cfg.get("max_parallel_clients", 1)
    if isinstance(parallel, bool) or not isinstance(parallel, int) or parallel < 1:
        raise ValueError("max_parallel_clients deve ser um inteiro positivo")
    if cfg["client_cpus"] <= 0:
        raise ValueError("client_cpus deve ser positivo para limitar o paralelismo")
    parallel = min(parallel, cfg["num_clients"])
    client_cpus = max(1, cfg["client_cpus"])
    device = device_for(cfg)
    print(f"Configuração: {config_path}", flush=True)
    print(f"Dispositivo: {device}; GPUs Ray por cliente: {cfg['client_gpus']}", flush=True)
    print(f"Simulação: até {parallel} cliente(s) simultâneo(s).", flush=True)
    print(f"Diretório de saída: {cfg['output']}", flush=True)
    if device.startswith("cuda"):
        if cfg["client_gpus"] <= 0:
            raise ValueError("Treino em CUDA requer client_gpus positivo para os workers Ray")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA solicitada, mas nenhuma GPU está disponível. Confira a GPU atribuída ao job.")
        print(f"GPU disponível no processo principal: {torch.cuda.get_device_name(device)}", flush=True)
    root = experiment_dir(cfg)

    # Metadados definem a CNN antes de os clientes gerarem imagens.
    metadata = dados.metadados(cfg["dataset"], cfg["data"])
    classes = int(metadata["n_classes"])
    channels = int(metadata["n_channels"])
    #cria diretório para essa execução 
    run_dir = root / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True)
    atomic_json(run_dir / "config.json", cfg)

    # Na referência, o servidor carrega o DINOv2 na avaliação da rodada zero,
    # antes do fit dos clientes. Aqui a CNN avalia pixels, então preparamos
    # explicitamente o mesmo cache para evitar downloads paralelos nos workers.
    print(f"Preparando backbone {cfg['generator']['backbone']} no cache do PyTorch...", flush=True)
    backbone = extrator.construir(cfg["generator"]["backbone"], cfg["data"], "cpu")
    del backbone

    # Roda a simulação federada após concluir o carregamento do backbone.
    # Limita o pool de atores, pois cada gerador mantém dados e modelos na RAM.
    run_simulation(server_app=make_server_app(cfg, root, channels, classes, run_dir),
        client_app=make_client_app(cfg, root, channels, classes), num_supernodes=cfg["num_clients"],
        backend_config={"init_args": {"num_cpus": ceil(parallel * client_cpus)},
                        "client_resources": {"num_cpus": client_cpus, "num_gpus": cfg["client_gpus"]}})
    if not (run_dir / "classifier.pt").exists():
        raise RuntimeError(f"Simulação sem checkpoint final válido. Consulte {run_dir / 'metrics.json'}")
    print(f"Resultados: {run_dir}")


if __name__ == "__main__":
    main()
