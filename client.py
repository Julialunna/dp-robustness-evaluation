"""Cliente Flower: somente CNN/MLP é federada; dados e geradores ficam locais."""
from pathlib import Path

import torch
from flwr.client import ClientApp, NumPyClient

from federado_dados import cached_synthetic, load_client_partition, synthetic_path
from federado_gerador import device_for, prepare_client
from federado_modelo import evaluate as evaluate_model
from federado_modelo import build_model, get_weights, loader, set_weights


class FlowerClient(NumPyClient):
    def __init__(self, cfg, root, cid, channels, classes, state_dir=None):
        self.cfg, self.cid, self.root = cfg, cid, Path(root)
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self.device = device_for(cfg)
        torch.manual_seed(cfg["seed"])
        self.input_space = cfg.get("input_space", "images")
        self.aggregation = cfg.get("aggregation", "fedavg")
        self.net = build_model(cfg, channels, classes).to(self.device)
        self.inputs = self.labels = None
        self._feddyn_grad = None

    def prepare_data(self):
        if self.inputs is not None:
            return
        if self.cfg.get("use_synthetic", True):
            folder = self.root / f"client_{self.cid:03d}"
            if not synthetic_path(self.cfg, self.root, self.cid).exists():
                images, labels = load_client_partition(self.cfg, self.cid)
                folder.mkdir(parents=True, exist_ok=True)
                prepare_client(self.cfg, self.cid, images, labels, folder)
            self.inputs, self.labels = cached_synthetic(self.cfg, self.root, self.cid)
        elif self.input_space == "embeddings":
            from federado_embeddings import real_embeddings
            self.inputs, self.labels = real_embeddings(self.cfg, self.root, "train", self.cid)
        else:
            self.inputs, self.labels = load_client_partition(self.cfg, self.cid)
        self.n = len(self.labels)
        if not self.n:
            raise ValueError(f"Dados de treino vazios: cliente {self.cid}")

    def get_parameters(self, config):
        return get_weights(self.net)

    def _load_feddyn_grad(self):
        if self.state_dir is not None:
            path = self.state_dir / f"feddyn_grad_{self.cid:03d}.pt"
            if path.exists():
                return [t.to(self.device) for t in torch.load(path, map_location=self.device, weights_only=True)]
        if self._feddyn_grad is not None:
            return [t.to(self.device) for t in self._feddyn_grad]
        return [torch.zeros_like(p) for p in self.net.parameters()]

    def _save_feddyn_grad(self, grads):
        cpu_grads = [g.detach().cpu() for g in grads]
        self._feddyn_grad = cpu_grads
        if self.state_dir is not None:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            torch.save(cpu_grads, self.state_dir / f"feddyn_grad_{self.cid:03d}.pt")

    def fit(self, parameters, config):
        self.prepare_data()
        set_weights(self.net, parameters)
        global_params = ([p.detach().clone() for p in self.net.parameters()]
                         if self.aggregation in ("fedprox", "feddyn") else None)
        feddyn_grad = self._load_feddyn_grad() if self.aggregation == "feddyn" else None
        mu = float(self.cfg.get("fedprox_mu", 0.01))
        alpha = float(self.cfg.get("feddyn_alpha", 0.01))
        seed = self.cfg["seed"] + self.cid + int(config["server_round"]) * self.cfg["num_clients"]
        torch.manual_seed(seed)
        batches = loader(self.inputs, self.labels, self.cfg["batch_size"], True, seed,
                         input_space=self.input_space)
        if self.input_space == "embeddings":
            optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.cfg["classifier_lr"],
                                          weight_decay=self.cfg["mlp"]["weight_decay"])
        else:
            optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg["classifier_lr"])
        self.net.train()
        total = count = steps = 0
        for _ in range(self.cfg["local_epochs"]):
            for x, y in batches:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(self.net(x), y)
                if self.aggregation == "fedprox":
                    prox = sum((p - g).pow(2).sum() for p, g in zip(self.net.parameters(), global_params))
                    loss = loss + 0.5 * mu * prox
                elif self.aggregation == "feddyn":
                    prox = sum((p - g).pow(2).sum() for p, g in zip(self.net.parameters(), global_params))
                    lin = sum((g_k * p).sum() for g_k, p in zip(feddyn_grad, self.net.parameters()))
                    loss = loss - lin + 0.5 * alpha * prox
                loss.backward()
                optimizer.step()
                total += loss.item() * len(y)
                count += len(y)
                steps += 1
        if self.aggregation == "feddyn":
            new_grad = [g_k - alpha * (p.detach() - g)
                        for g_k, p, g in zip(feddyn_grad, self.net.parameters(), global_params)]
            self._save_feddyn_grad(new_grad)
        metrics = {"train_loss": total / count}
        if self.aggregation == "fednova":
            metrics["tau"] = float(max(steps, 1))
        return get_weights(self.net), self.n, metrics

    def evaluate(self, parameters, config):
        """Avalia o modelo global no val real local, sem preparar geradores ou sintéticos."""
        set_weights(self.net, parameters)
        if self.input_space == "embeddings":
            from federado_embeddings import real_embeddings
            inputs, labels = real_embeddings(self.cfg, self.root, "val", self.cid)
        else:
            inputs, labels = load_client_partition(self.cfg, self.cid, split="val")
        batches = loader(inputs, labels, self.cfg["batch_size"], input_space=self.input_space)
        loss, metrics = evaluate_model(self.net, batches, self.device)
        return loss, len(labels), {"client_id": self.cid, **metrics}


def make_client_app(cfg, root, channels, classes, state_dir=None):
    def client_fn(context):
        cid = int(context.node_config["partition-id"])
        return FlowerClient(cfg, root, cid, channels, classes, state_dir=state_dir).to_client()
    return ClientApp(client_fn=client_fn)
