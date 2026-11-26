"""Servidor Flower/FedAvg com validação e teste reais centralizados."""
import random
from pathlib import Path

import torch
from flwr.common import ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg

from artefatos import atomic_json, atomic_write
from federado_dados import load_real_split
from federado_gerador import device_for
from federado_modelo import build_model, classifier_spec, evaluate, get_weights, loader, set_weights


class StrictFedAvg(FedAvg):
    """Uma rodada com falha interrompe o experimento e fica registrada nas métricas."""
    def __init__(self, record_round, on_evaluate_success, **kwargs):
        super().__init__(accept_failures=False, **kwargs)
        self.record_round = record_round
        self.on_evaluate_success = on_evaluate_success

    def aggregate_fit(self, server_round, results, failures):
        if failures or not results:
            self.record_round(server_round, {"status": "failed", "fit_clients": len(results),
                                             "fit_failures": len(failures)})
            raise RuntimeError(f"Rodada {server_round} rejeitada: {len(results)} resultados e "
                               f"{len(failures)} falhas. Treinamento interrompido.")
        parameters, metrics = super().aggregate_fit(server_round, results, failures)
        self.record_round(server_round, {"status": "trained", "fit_clients": len(results),
                                         "fit_failures": 0, **metrics})
        return parameters, metrics

    def aggregate_evaluate(self, server_round, results, failures):
        if failures or not results:
            self.record_round(server_round, {"status": "failed", "evaluation_clients": len(results),
                                             "evaluation_failures": len(failures)})
            raise RuntimeError(f"Avaliação da rodada {server_round} rejeitada: {len(results)} resultados e "
                               f"{len(failures)} falhas.")
        loss, _ = super().aggregate_evaluate(server_round, results, failures)
        local_metrics = {
            f"client_{int(result.metrics['client_id']):03d}": {
                "num_examples": result.num_examples, "loss": result.loss,
                **{name: value for name, value in result.metrics.items() if name != "client_id"},
            }
            for _, result in results
        }
        self.record_round(server_round, {"client_validation": local_metrics,
                                         "evaluation_clients": len(results), "evaluation_failures": 0})
        self.on_evaluate_success(server_round)
        # A perda é aditiva e pode ser ponderada. F1 e balanced accuracy ficam por cliente.
        return loss, {}


def make_server_app(cfg, root, channels, classes, run_dir):
    def server_fn(context):
        device = device_for(cfg)
        torch.manual_seed(cfg["seed"])
        random.seed(cfg["seed"])
        net = build_model(cfg, channels, classes).to(device)
        input_space = cfg.get("input_space", "images")

        def real_loader(split):
            if input_space == "embeddings":
                from federado_embeddings import real_embeddings
                inputs, labels = real_embeddings(cfg, root, split)
            else:
                inputs, labels = load_real_split(cfg, split, cfg["limit_eval"])
            return loader(inputs, labels, cfg["batch_size"], input_space=input_space)

        validation = real_loader("val")
        # O teste é aberto após treino, validação centralizada e validações locais finais.
        history = {}
        final_parameters = None

        def record_round(server_round, values):
            history.setdefault(server_round, {"round": server_round}).update(values)
            atomic_json(Path(run_dir) / "history.json", [history[r] for r in sorted(history)])

        def evaluate_fn(server_round, parameters, config):
            nonlocal final_parameters
            if server_round > 0 and history.get(server_round, {}).get("status") != "trained":
                raise RuntimeError(f"Rodada {server_round} não teve agregação bem-sucedida.")
            set_weights(net, parameters)
            if server_round == cfg["rounds"]:
                final_parameters = [array.copy() for array in parameters]
            loss, metrics = evaluate(net, validation, device)
            record = {"val_loss": loss, **{f"val_{name}": value for name, value in metrics.items()}}
            if server_round == 0:
                record["status"] = "initial"
            record_round(server_round, record)
            return loss, metrics

        def on_evaluate_success(server_round):
            if server_round != cfg["rounds"]:
                return
            if final_parameters is None:
                raise RuntimeError("Pesos globais finais ainda não foram avaliados após a agregação")
            set_weights(net, final_parameters)
            test = real_loader("test")
            test_loss, test_metrics = evaluate(net, test, device)
            final_metrics = {"test_loss": test_loss,
                             **{f"test_{name}": value for name, value in test_metrics.items()}}
            if cfg.get("robustness", {}).get("enabled", False):
                from federado_robustez import evaluate_robustness
                final_metrics["robustness"] = evaluate_robustness(net, cfg, root, test_loss, test_metrics)
            checkpoint = {"state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                          "channels": channels, "classes": classes,
                          "width": cfg["classifier_width"], "config": cfg,
                          "model_spec": classifier_spec(cfg, channels, classes)}
            atomic_write(Path(run_dir) / "classifier.pt", lambda fh: torch.save(checkpoint, fh))
            atomic_json(Path(run_dir) / "metric.json", final_metrics)
            record_round(server_round, {"status": "completed", **final_metrics})

        strategy = StrictFedAvg(record_round=record_round, on_evaluate_success=on_evaluate_success,
            initial_parameters=ndarrays_to_parameters(get_weights(net)),
            fraction_fit=cfg["fraction_fit"], min_fit_clients=max(1, int(cfg["num_clients"] * cfg["fraction_fit"])),
            min_available_clients=cfg["num_clients"], fraction_evaluate=1.0,
            min_evaluate_clients=cfg["num_clients"],
            evaluate_fn=evaluate_fn, on_fit_config_fn=lambda r: {"server_round": r},
            fit_metrics_aggregation_fn=lambda results: {"train_loss": sum(n * m["train_loss"] for n, m in results)
                                                       / sum(n for n, _ in results)},
            evaluate_metrics_aggregation_fn=lambda results: {})
        return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=cfg["rounds"]))
    return ServerApp(server_fn=server_fn)
