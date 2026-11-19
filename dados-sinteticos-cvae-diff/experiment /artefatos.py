"""Publica artefatos completos sem substituir o destino por uma escrita parcial."""
import json
import os
from pathlib import Path
import tempfile


def atomic_write(path, writer):
    """writer recebe um arquivo binário temporário, no mesmo filesystem do destino."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as fh:
            temporary = Path(fh.name)
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_write(path, lambda fh: fh.write(json.dumps(value, indent=2).encode("utf-8")))
