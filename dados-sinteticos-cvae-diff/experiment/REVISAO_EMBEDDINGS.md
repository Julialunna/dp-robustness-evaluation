# Roteiro da revisão do experimento de embeddings

Registro da revisão por função solicitada pelo usuário. Os itens pendentes ainda
serão discutidos; sua implementação não significa aprovação da revisão.

## Ponto atual

- Ajuste solicitado implementado: fábricas separadas `model_cnn()` e `model_mlp()`.
  `build_model()` passou a delegar a construção para essas funções.
- `classifier_spec()` continua retornando somente a descrição da arquitetura.
- `model` permanece como alias de `model_cnn` para os testes e chamadas antigos.
- A lista original foi apresentada até `synthetic_path()`; o item seguinte é `cached_synthetic()`.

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

Na implementação inicial de embeddings, `experiment /cvae.py` era idêntico ao
`dados-sinteticos-cvae-diff/cvae.py`, com SHA-256:

```text
638a6b1a2dc850ee74b8c265ad2d494ef9ee500b78da4f80c30cca64b5a2f00b
```

Depois foi acrescentado DP opcional somente em `cvae.treinar()`: Opacus envolve
o CVAE completo para treino privado com Adam (LR 0.001). Arquitetura, perda, normalização, checkpoint e
`CVAE.gerar()` foram mantidos. Com DP desativada, pesos, perdas e época escolhida
foram comparados com a versão original e permaneceram idênticos. Cada cliente
treina seus próprios pesos; a saída salva os embeddings antes da difusão.

Funções alteradas para essa opção: `cvae.treinar()` (ramo DP),
`federado_gerador.prepare_client()` (repassa `generator.dp`),
`federado_dados.load_config()` (validação) e `experiment_dir()` (assinatura do cache).
Opacus foi acrescentado ao `requirements.txt`; não há novas métricas nem artefatos.

## Acréscimo: robustez somente na última rodada

Solicitado depois da revisão original. CVAE, agregação FedAvg, pesos do DINOv2,
MLP e estratégia de treino permanecem com suas implementações existentes.

| Arquivo | Função | Alteração |
| --- | --- | --- |
| `extrator.py` | `_um_lote()` | Ruído opcional em float32 e clipping na resolução original, resize para 224x224 e normalização ImageNet. |
| `extrator.py` | `extrair()` | Sigma/seed opcionais e gerador local de ruído, sem alterar o caminho limpo. |
| `federado_embeddings.py` | `real_embeddings()` | Corrupção restrita ao teste centralizado; caches separados por sigma/seed e versão `gaussian_pre_resize_v3`. |
| `federado_dados.py` | `load_config()` | Opções de robustez validadas; habilitação ausente equivale a false. |
| `federado_robustez.py` | `evaluate_robustness()` | Nova avaliação das condições e diferenças contra o teste limpo, sem treino. |
| `server.py` | `evaluate_fn()` | Guarda cópia dos parâmetros globais recebidos após a agregação final. |
| `server.py` | `on_evaluate_success()` | Usa os pesos finais para o teste limpo e robustez, somente após a última rodada. |

`config_federado.json` habilita explicitamente os sigmas 0, 0.08, 0.16 e 0.28,
preservando o `use_synthetic: false` que já estava no arquivo. `tests/test_robustez.py`
verifica pré-processamento, caches, sementes, pesos finais e execução somente na
rodada 20. Os testes anteriores definem a robustez como desativada para exercitar
o comportamento anterior, independentemente da configuração escolhida para o job.
