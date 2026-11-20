# Roteiro da revisão do experimento de embeddings

Registro da revisão por função solicitada pelo usuário. Os itens pendentes ainda
serão discutidos; sua implementação não significa aprovação da revisão.

## Ponto atual

- Ajuste solicitado implementado: fábricas separadas `model_cnn()` e `model_mlp()`.
  `build_model()` passou a delegar a construção para essas funções.
- `classifier_spec()` continua retornando somente a descrição da arquitetura.
- `model` permanece como alias de `model_cnn` para os testes e chamadas antigos.
- Próximo item a discutir: `build_model()`.

## Lista de funções criadas ou alteradas

| Arquivo | Função/método | Alteração e situação da revisão |
| --- | --- | --- |
| `federado_modelo.py` | `model_cnn()` | Renomeação da fábrica CNN original; separação solicitada implementada. |
| `federado_modelo.py` | `model_mlp()` | Fábrica da MLP extraída de `build_model()`; separação solicitada implementada. |
| `federado_modelo.py` | `classifier_spec()` | Nova descrição de CNN/MLP; separação entre descrição e construção esclarecida. |
| `federado_modelo.py` | `build_model()` | Novo seletor CNN/MLP; próximo item da discussão. |
| `federado_modelo.py` | `Embeddings.__init__()`, `__len__()`, `__getitem__()` | Novo dataset float32; discussão pendente. |
| `federado_modelo.py` | `loader()` | Seleção do dataset de imagens ou embeddings; discussão pendente. |
| `federado_dados.py` | `load_config()` | Validação da representação e parâmetros MLP; discussão pendente. |
| `federado_dados.py` | `experiment_dir()` | Assinaturas por representação e parâmetros utilizados; discussão pendente. |
| `federado_dados.py` | `synthetic_path()` | Novo caminho por tipo de sintético; discussão pendente. |
| `federado_dados.py` | `cached_synthetic()` | Novo carregamento por representação; discussão pendente. |
| `federado_embeddings.py` | `read_embeddings()` | Nova leitura e validação dos caches; discussão pendente. |
| `federado_embeddings.py` | `real_embeddings()` | Nova extração/cache de embeddings reais; discussão pendente. |
| `federado_gerador.py` | `prepare_client()` | Saída direta do CVAE antes da difusão e validação interna não vazia; discussão pendente. |
| `client.py` | `FlowerClient.__init__()` | Seleção do classificador e representação; discussão pendente. |
| `client.py` | `FlowerClient.prepare_data()` | Seleção de dados reais/sintéticos e imagens/embeddings; discussão pendente. |
| `client.py` | `FlowerClient.fit()` | Carregador por representação e AdamW para embeddings; discussão pendente. |
| `client.py` | `FlowerClient.evaluate()` | Avaliação local em embeddings reais; discussão pendente. |
| `server.py` | `server_fn()` dentro de `make_server_app()` | Construção do classificador e validação real; discussão pendente. |
| `server.py` | `real_loader()` dentro de `server_fn()` | Novo carregador de avaliação centralizada; discussão pendente. |
| `server.py` | `on_evaluate_success()` | Representação do teste e arquitetura no checkpoint; discussão pendente. |
| `federado.py` | `main()` | Logs de arquitetura e preparação do backbone; discussão pendente. |

Também foram alterados `config_federado.json` e `FEDERADO.md` e criado
`tests/test_embeddings.py`, com dez testes e seus auxiliares.

## CVAE utilizado

`experiment /cvae.py` não foi modificado. Seu SHA-256 é igual ao de
`dados-sinteticos-cvae-diff/cvae.py`:

```text
638a6b1a2dc850ee74b8c265ad2d494ef9ee500b78da4f80c30cca64b5a2f00b
```

O fluxo chama `cvae.treinar()` e `CVAE.gerar()` originais. Cada cliente treina
seus próprios pesos; a nova saída salva os embeddings antes da difusão.
