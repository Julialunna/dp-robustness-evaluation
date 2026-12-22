# dp-robustness-evaluation

O projeto CVAE e os experimentos federados ficam diretamente na raiz deste repositório.
A cópia em `experiment/` continua disponível para empacotar e executar jobs.

## Estrutura

- `federado.py`, `client.py` e `server.py`: treinamento federado.
- `run_experiments.py` e `experiment.py`: cenários, repetições e retomada.
- `cvae.py`, `extrator.py` e `federado_gerador.py`: geração de embeddings sintéticos.
- `federado_robustez.py`: avaliação de robustez.
- `experiment/`: implementação para execução independente dos jobs.
- `tests/`: testes do projeto CVAE.
- `legacy/`: arquivos que antes ocupavam a raiz, preservados com seus conteúdos originais.

Consulte [FEDERADO.md](FEDERADO.md) e [LEIA-ME.md](LEIA-ME.md) para os detalhes de execução.

## Executar

```bash
python federado.py --config config_federado.json
```

As opções de `run_experiments.py`, as agregações, as avaliações e os hiperparâmetros foram preservados.
