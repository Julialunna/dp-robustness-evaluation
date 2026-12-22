"""Servidor Flower/FedAvg com validação e teste reais centralizados."""
import random
from pathlib import Path

import numpy as np
import torch
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg

from artefatos import atomic_json, atomic_write
from federado_dados import load_real_split
from federado_gerador import device_for
from federado_modelo import build_model, classifier_spec, evaluate, get_weights, loader, set_weights


class StrictFedAvg(FedAvg):
    """Uma rodada com falha interrompe o experimento e fica registrada nas métricas."""
    def __init__(self, record_round, on_evaluate_success, aggregation="fedavg",
                 num_clients=1, feddyn_alpha=0.01, **kwargs):
        super().__init__(accept_failures=False, **kwargs)
        self.record_round = record_round
        self.on_evaluate_success = on_evaluate_success
        self.aggregation = aggregation
        self.num_clients = num_clients
        self.feddyn_alpha = float(feddyn_alpha)
        self.current_weights = (parameters_to_ndarrays(kwargs["initial_parameters"])
                                if "initial_parameters" in kwargs else None)
        self.feddyn_h = ([np.zeros_like(w) for w in self.current_weights]
                         if self.current_weights is not None else None)

    def aggregate_fit(self, server_round, results, failures):
        if failures or not results:
            self.record_round(server_round, {"status": "failed", "fit_clients": len(results),
                                             "fit_failures": len(failures)})
            raise RuntimeError(f"Rodada {server_round} rejeitada: {len(results)} resultados e "
                               f"{len(failures)} falhas. Treinamento interrompido.")
        if self.aggregation in ("fednova", "feddyn") and self.current_weights is not None:
            client_weights = [parameters_to_ndarrays(res.parameters) for _, res in results]
            if self.aggregation == "fednova":
                total = sum(res.num_examples for _, res in results)
                probs = [res.num_examples / total for _, res in results]
                taus = [max(float(res.metrics.get("tau", 1.0)), 1.0) for _, res in results]
                tau_eff = sum(p * t for p, t in zip(probs, taus))
                new_weights = [
                    (w_prev + tau_eff * sum(p * (w_k[i] - w_prev) / t
                                            for p, t, w_k in zip(probs, taus, client_weights))).astype(w_prev.dtype, copy=False)
                    for i, w_prev in enumerate(self.current_weights)
                ]
            else:
                alpha = self.feddyn_alpha
                inv_s = 1.0 / len(client_weights)
                inv_k = 1.0 / max(self.num_clients, len(client_weights))
                new_weights = []
                for i, w_prev in enumerate(self.current_weights):
                    delta_sum = sum(w_k[i] - w_prev for w_k in client_weights)
                    self.feddyn_h[i] = (self.feddyn_h[i] - alpha * inv_k * delta_sum).astype(w_prev.dtype, copy=False)
                    avg_w = inv_s * sum(w_k[i] for w_k in client_weights)
                    new_weights.append((avg_w - self.feddyn_h[i] / alpha).astype(w_prev.dtype, copy=False))
            self.current_weights = [w.copy() for w in new_weights]
            parameters = ndarrays_to_parameters(new_weights)
            metrics = (self.fit_metrics_aggregation_fn([(res.num_examples, res.metrics) for _, res in results])
                       if self.fit_metrics_aggregation_fn else {})
        else:
            parameters, metrics = super().aggregate_fit(server_round, results, failures)
            if parameters is not None:
                self.current_weights = parameters_to_ndarrays(parameters)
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
            aggregation=cfg.get("aggregation", "fedavg"),
            num_clients=cfg["num_clients"], feddyn_alpha=cfg.get("feddyn_alpha", 0.01),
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
