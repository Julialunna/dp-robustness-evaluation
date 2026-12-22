"""CNN de imagens ou MLP de embeddings, serialização Flower e métricas."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class Images(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(self.images[i], copy=True)).float() / 127.5 - 1
        x = x.unsqueeze(0) if x.ndim == 2 else x.permute(2, 0, 1)
        return x, int(self.labels[i])


class Embeddings(Dataset):
    """Mantém os vetores float32 na escala DINOv2, sem transformação de pixels."""
    def __init__(self, embeddings, labels):
        self.embeddings, self.labels = embeddings, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.embeddings[i], dtype=np.float32, copy=True)), int(self.labels[i])


def loader(images, labels, batch, shuffle=False, seed=0, input_space="images"):
    dataset = Embeddings if input_space == "embeddings" else Images
    return DataLoader(dataset(images, labels), batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))


def model_cnn(channels, classes, width):
    return nn.Sequential(nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(width, width * 2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(width * 2, width * 4, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(width * 4, classes))


def model_mlp(input_dim, classes, hidden_dims, dropout):
    layers = [nn.LayerNorm(input_dim)]
    previous = input_dim
    for width in hidden_dims:
        layers.extend([nn.Linear(previous, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)])
        previous = width
    layers.append(nn.Linear(previous, classes))
    return nn.Sequential(*layers)


# Compatibilidade com os testes e chamadas anteriores que importam a CNN como model.
model = model_cnn


def classifier_spec(cfg, channels, classes):
    if cfg.get("input_space", "images") == "images":
        return {"type": "cnn", "input_space": "images", "channels": channels,
                "width": cfg["classifier_width"], "classes": classes}
    from extrator import DIMS
    return {"type": "mlp", "input_space": "embeddings", "classes": classes,
            "input_dim": DIMS[cfg["generator"]["backbone"]],
            "backbone": cfg["generator"]["backbone"],
            "hidden_dims": cfg["mlp"]["hidden_dims"], "dropout": cfg["mlp"]["dropout"]}


def build_model(cfg, channels, classes):
    spec = classifier_spec(cfg, channels, classes)
    if spec["type"] == "cnn":
        return model_cnn(channels, classes, cfg["classifier_width"])
    return model_mlp(spec["input_dim"], classes, spec["hidden_dims"], spec["dropout"])


def get_weights(net):
    return [x.detach().cpu().numpy().copy() for x in net.state_dict().values()]


def set_weights(net, arrays):
    state = net.state_dict()
    if len(state) != len(arrays):
        raise ValueError("Número de parâmetros incompatível")
    net.load_state_dict({k: torch.as_tensor(a.copy(), dtype=v.dtype) for (k, v), a in zip(state.items(), arrays)}, strict=True)


@torch.no_grad()
def evaluate(net, batches, device):
    net.eval()
    total = loss = 0
    confusion = None
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        out = net(x)
        loss += nn.functional.cross_entropy(out, y, reduction="sum").item()
        classes = out.size(1)
        indices = (y * classes + out.argmax(1)).cpu()
        counts = torch.bincount(indices, minlength=classes * classes).reshape(classes, classes)
        confusion = counts if confusion is None else confusion + counts
        total += len(y)
    # Linhas: classe real; colunas: classe prevista. Calculamos sobre todo o split.
    tp = confusion.diag().double()
    support = confusion.sum(1)
    predicted = confusion.sum(0)
    present = support > 0
    return loss / total, {
        "accuracy": tp.sum().item() / total,
        "balanced_accuracy": (tp[present] / support[present]).mean().item(),
        "f1_macro": (2 * tp[present] / (support[present] + predicted[present])).mean().item(),
    }
