# Gerador de dados sintéticos (MedMNIST): CVAE de embeddings + difusão

Este código treina um gerador de imagens sintéticas e gera um conjunto sintético rotulado. Ele **só treina e gera**:
não tem privacidade diferencial, aprendizado federado nem avaliação dos sintéticos. É um ponto de partida para vocês
explorarem.

## A ideia

O gerador tem dois estágios:

```
                       estágio 1 (cvae.py)                      estágio 2 (difusao.py)
classe y ──► z ~ N(0, I) ──► CVAE ──► embedding DINOv2 (384 números) ──► difusão ──► imagem 64x64
```

- **Estágio 1: CVAE.** Aprende a distribuição dos embeddings DINOv2 de cada classe. É o mesmo CVAE do dp_FL
  (`dp_cvae.py`), com uma mudança: os embeddings são padronizados antes do treino (z-score por dimensão).
- **Estágio 2: difusão.** Uma U-Net aprende a desenhar uma imagem a partir de um embedding: p(imagem | embedding).
  O embedding de entrada pode vir de uma imagem real ou do CVAE.
  - **Por que difusão:** um decodificador determinístico (embedding → imagem, treinado com erro de pixel) devolve a
    média das imagens possíveis, e a imagem sai borrada. A difusão sorteia uma imagem compatível com o embedding, e o
    detalhe fino sai nítido.
- **Para gerar:** escolha a classe, sorteie um embedding com o CVAE e desenhe a imagem com a difusão.

Os embeddings vêm do DINOv2 ViT-S/14 congelado, com o pré-processamento do dp_FL (`extractor.py`): a imagem é
ampliada para 224 e a saída é o token CLS.

## Arquivos

| arquivo | o que faz |
|---|---|
| `treinar.py` | lê o dataset, extrai os embeddings (com cache), treina o CVAE e a difusão, salva os modelos |
| `gerar.py` | carrega os modelos e gera N imagens sintéticas com rótulos |
| `cvae.py` | estágio 1: o CVAE |
| `difusao.py` | estágio 2: a U-Net, o treino e a amostragem |
| `extrator.py` | embeddings DINOv2 |
| `dados.py` | lê o `<flag>_64.npz` do MedMNIST; se faltar, baixa do Zenodo com md5 conferido |
| `run.sh` | os estágios (`check`, `smoke`, `treinar`, `gerar`, `tudo`); o Flautim chama este script |
| `flautim.yaml`, `.flautimignore`, `requirements.txt` | os jobs do Flautim |
| `metadata/` | nomes das classes e URLs dos 8 MedMNIST (o código roda mesmo sem o dataset montado) |
| `modelos/` | vazia; coloque aqui modelos já treinados para só gerar (ver abaixo) |

## Como rodar no Flautim

Abra a pasta na extensão do Flautim e lance os jobs nesta ordem:

| job | o que faz | tempo |
|---|---|---|
| `sint-check` | confere Python, torch, GPU, os arquivos do dataset e se o DINOv2 carrega | 1–2 min |
| `sint-smoke` | treino e geração em miniatura (BloodMNIST, 1000 imagens, 2 épocas); a saída vai para `smoke/` | ~10 min (estimativa) |
| `sint-path` | PathMNIST completo: embeddings, CVAE, difusão e 10 000 sintéticos | ~3 h (estimativa) |
| `sint-gerar-path` | só gera, com modelos copiados para `modelos/pathmnist/` | ~30 min |

As imagens do `sint-smoke` saem como ruído, o que é esperado com 2 épocas. Ele só confere que tudo roda até o fim.

Para outro dataset, troque `pathmnist` no comando do job. As opções são `bloodmnist`, `dermamnist`, `octmnist`,
`tissuemnist`, `organamnist`, `organcmnist` e `organsmnist`.

Para mudar hiperparâmetros sem editar o código, descomente `EXTRA_TREINO` ou `EXTRA_GERAR` no `flautim.yaml`.

## Como rodar na sua máquina

```bash
pip install -r requirements.txt
# teste rápido, roda em CPU (~1 min):
python treinar.py --flag bloodmnist --data /caminho/do/dataset --saida ../output \
       --limite 300 --epocas 1 --epocas-cvae 2 --largura 32 --mult 1,1,1,1 --blocos 1 --passos 4
python gerar.py --modelos ../output/modelos/bloodmnist --n 100 --passos 4 --saida ../output
# a sério (precisa de GPU):
python treinar.py --flag pathmnist --data /caminho/do/dataset --saida ../output
python gerar.py --modelos ../output/modelos/pathmnist --saida ../output
```

- `--data` é a pasta com `pathmnist_64.npz` etc. Se o arquivo não estiver lá, o código baixa do Zenodo para
  `<saida>/dados/`.
- O DINOv2 ViT-S/14 vem do `torch.hub`, por isso a primeira execução precisa de internet. Sem internet, use
  `--backbone dinov2_vitb14`: ele lê os pesos de `<data>/metadata/weights/` e gera embeddings de 768 números.

## O que sai

```
<saida>/
  modelos/<flag>/
    cvae.pt, difusao.pt          os dois modelos
    historico_cvae.csv           perda por época, no treino e na validação
    historico_difusao.csv
    amostras.png                 8 imagens geradas por classe no fim do treino: olhe esta figura primeiro
    config.json                  argumentos, tempos, versões
  sinteticos/
    sinteticos_<flag>.npz        o conjunto sintético
    amostras_<flag>.png
  emb/                           cache dos embeddings (reaproveitado se rodar de novo)
  logs/
```

A difusão é salva no fim de cada época. Se o job cair no meio, o `difusao.pt` tem a última época completa.

**Como ler os sintéticos:**

```python
import numpy as np
z = np.load("sinteticos_pathmnist.npz")
X = z["images"]       # (N, 64, 64, 3) uint8, como o train_images do MedMNIST (sem o canal nos datasets em cinza)
y = z["labels"]       # (N,) int64
E = z["embeddings"]   # (N, 384) float32: o embedding DINOv2 que o CVAE sorteou para cada imagem
nomes = z["classes"]  # nomes das classes
```

Por padrão as classes saem na proporção do treino. Com `--balanceado`, saem com o mesmo número por classe.

## Parâmetros principais

| parâmetro | padrão | efeito |
|---|---|---|
| `--epocas-cvae` | 30 | épocas do CVAE (rápido: ~1 s por época) |
| `--latente`, `--oculta`, `--beta` | 32, 256, 1,0 | tamanho do CVAE e peso do termo KL |
| `--epocas` | 20 | épocas da difusão; é aqui que vai o tempo |
| `--largura`, `--mult`, `--blocos` | 64, `1,2,3,4`, 2 | tamanho da U-Net (23 M parâmetros no padrão) |
| `--cond-classe` | 0 | 1 condiciona a difusão também na classe, além do embedding |
| `--passos` | 50 | passos de amostragem: menos é mais rápido, com imagens piores |
| `--guia` | 2,0 | o quanto a imagem obedece ao embedding (1 = sem guia; valores maiores reforçam o embedding e reduzem a variedade) |
| `--n` (gerar) | 10 000 | quantos sintéticos gerar |
| `--limite` | 0 | usa só esse número de imagens por split; serve para testes |

## Tempo e memória

Os tempos medidos vêm de um job anterior com a mesma difusão, rodado no perfil `medio` do Flautim (MIG 1g.18gb):

- **Embeddings do PathMNIST:** ~2,5 min, só na primeira vez (depois vêm do cache).
- **Difusão:** ~197 s por época em 45 mil imagens, ou seja, ~6,5 min por época nas 90 mil do treino. As 20 épocas
  padrão levam ~2,2 h.
- **Geração:** ~6 imagens por segundo, ou seja, ~27 min para 10 000.
- **CPU:** só para testes. Com o tamanho padrão, gerar 36 imagens levou ~5 min numa CPU de 16 núcleos.
- **Memória:** num teste em CPU, `--mult 1,2` estourou a memória. Com essa opção, a atenção do meio da U-Net fica
  em 32×32. Para testes pequenos, use `--mult 1,1,1,1 --blocos 1`.

## O que este código não faz

- **Não avalia os sintéticos.** A avaliação usada no projeto está em `../cvae_embeddings/gerador_imagens.py`:
  - um classificador fixo nas imagens geradas;
  - TSTR (treinar em sintéticos, testar em reais);
  - Fréchet e precision/recall/density/coverage;
  - memorização.
- **Sem DP e sem divisão privada/pública.** Os dois estágios treinam no treino inteiro.
- **64×64.** `--size 128` funciona com o `.npz` 128 do Zenodo, mas a difusão fica ~4× mais cara.
- **Embeddings diferentes dos do dp_FL.** O dp_FL extrai os embeddings das imagens 224 do Hugging Face. Aqui eles
  vêm das imagens 64 ampliadas para 224, então os valores não são os mesmos.

## Referência: o que esperar

Rode o código antes de ler esta seção.

A mesma arquitetura já rodou uma vez no PathMNIST (job `cvae-ger-path`, 2026-11-04). Naquela execução, o CVAE treinou
numa metade do treino e a difusão na outra, com 40 épocas. Uma ResNet-18 treinada em imagens reais avaliou o
resultado:

- **Reconstruções** (difusão a partir do embedding de uma imagem real da validação): acurácia balanceada **0,93**.
- **Sintéticos:** **0,87**. As classes mais difíceis foram debris e estroma.
- **TSTR, ResNet treinada em 10 000 sintéticos:**
  - **0,75** no teste real, contra 0,68 com 10 000 reais;
  - **0,82** na validação, contra 0,86 com 10 000 reais.
- **Ressalvas:** foi uma semente só, e a base real estava instável. Na mesma origem dos dados, os sintéticos treinam
  quase tão bem quanto o real. Não está estabelecido que treinem melhor.

Os modelos daquele job leem direto no `gerar.py`:

```bash
python gerar.py --cvae caminho/cvae_privado.pt --difusao caminho/difusao.pt --flag pathmnist
```

## Aprendizado federado com imagens sintéticas

O fluxo sem DP com geradores locais CVAE + difusão, clientes/servidor Flower,
particionamento IID ou Dirichlet e cache por cliente está descrito em [FEDERADO.md](FEDERADO.md).
Os parâmetros ficam em `config_federado.json`; execute `python3 federado.py`.








# FedAvg com imagens ou embeddings reais/sintéticos (DP opcional no CVAE)

O modo sintético usa CVAE com DP opcional e a difusão original. `client.py` implementa `NumPyClient`/`ClientApp`;
`server.py` implementa `ServerApp` com FedAvg, inspirado em `dp-robustness-evaluation`.
Somente o classificador (CNN ou MLP) é agregado. CVAE e difusão são independentes em cada cliente.
A simulação representa clientes na mesma máquina; não é uma implantação em máquinas remotas.

## Experimento atual: embeddings CVAE + MLP

O modo CVAE + MLP usa `input_space: "embeddings"` e `use_synthetic: true`.
Com `use_synthetic: false`, a mesma MLP treina em embeddings reais. O arquivo de
configuração define o modo da execução; os exemplos abaixo usam 5 clientes,
20 rodadas e saída em `/output`.

```text
Treino local: imagens train -> DINOv2 congelado -> CVAE local -> embeddings sintéticos -> MLP
Avaliação:    imagens reais val/test -> mesmo DINOv2 congelado -> MLP global
```

O CVAE mantém sua arquitetura e perda: padronização ajustada somente no treino
interno e seleção da melhor época na validação interna. `CVAE.gerar()` amostra o
latente e devolve vetores de 384 dimensões na escala original do DINOv2 ViT-S/14.
É gerado um embedding por rótulo da partição local completa, preservando as contagens
por classe. Classes ausentes não são inventadas. Não há mistura com embeddings reais
no treino da MLP sintética. CVAE e backbone não participam do FedAvg.

A MLP usa `LayerNorm(384)`, seguida de três blocos
`Linear -> LayerNorm -> GELU -> Dropout(0.2)`, com larguras 512, 256 e 128,
e uma camada linear de saída com um logit por classe. A perda é entropia cruzada;
o otimizador local é AdamW com LR `classifier_lr` e `weight_decay: 0.0001`.
LayerNorm opera por exemplo; não há estatísticas BatchNorm por cliente.
O carregador preserva vetores float32, sem normalização de pixels nem z-score local adicional.

A difusão e `gerar.py` não são importados ou executados nesse caminho. Parâmetros
como `warmup`, `diffusion_epochs`, `steps` e `guidance` são ignorados, inclusive na
assinatura do cache. O DINOv2 continua necessário para treinar o CVAE e avaliar a MLP.

| `input_space` | `use_synthetic` | Dados de treino | Classificador |
| --- | --- | --- | --- |
| `images` | `false` | Imagens reais | CNN original com Adam |
| `images` | `true` | Imagens CVAE + difusão | CNN original com Adam |
| `embeddings` | `false` | Embeddings reais do DINOv2 | MLP com AdamW |
| `embeddings` | `true` | Embeddings sintéticos do CVAE | MLP com AdamW |

Para comparar a MLP em embeddings reais e sintéticos, altere apenas `use_synthetic`
e mantenha particionamento, seed, arquitetura e hiperparâmetros iguais.
Configurações antigas sem `input_space` usam `images`; sem `use_synthetic`, usam `true`.

Embeddings reais de avaliação são extraídos uma vez por cache, incluindo quando
Flower recria um cliente. O split `val` é avaliado a cada rodada, com rodada zero
centralizada; `test` só é aberto após treino e validações locais finais bem-sucedidos.
Nenhum parâmetro de normalização ou gerador é ajustado em `val` ou `test`.

```text
/output/<assinatura>/
  client_000/
    synthetic_embeddings.npz   # embeddings float32 (N, D), labels int64 (N,)
    real_val_limit_0.npz       # embeddings reais da validação local
  client_001/...
  server/
    real_val_limit_0.npz
    real_test_limit_0.npz      # criado somente ao final
  runs/<execucao>/
    config.json
    history.json          # histórico completo por rodada
    metric.json           # avaliação final limpa e com ruído, se habilitado
    classifier.pt
```

Com `use_synthetic: false`, os clientes mantêm `real_train_limit_0.npz` em vez de
`synthetic_embeddings.npz`. Os nomes incluem o limite de subamostragem para evitar
reutilizar uma validação de tamanho diferente. A assinatura separa fonte, backbone,
particionamento, representação e modo real/sintético. Alterar a arquitetura/LR da
MLP reutiliza os embeddings. O checkpoint registra `model_spec` (tipo, dimensão de
entrada, camadas, dropout, backbone e classes), além da configuração e pesos.

## Robustez gaussiana somente no teste final

O bloco opcional abaixo está habilitado explicitamente em `config_federado.json`:

```json
"robustness": {
  "enabled": true,
  "sigmas": [0.0, 0.08, 0.16, 0.28],
  "noise_seed": 42
}
```

Se o bloco estiver ausente ou `enabled` for `false`, o comportamento anterior é
mantido: validação limpa durante as rodadas e apenas teste limpo no final.
Essa avaliação funciona com `input_space: "images"` (CNN) e `"embeddings"`
(DINOv2 + MLP), com treino real ou sintético conforme `use_synthetic`.
Na CNN, o ruído é aplicado aos pixels em `[0,1]`, seguido de clipping e
normalização para `[-1,1]`, preservando resolução e canais, sem passar pelo DINOv2.

Somente após a agregação FedAvg da última rodada (`rounds`, atualmente 20),
a validação centralizada e as validações locais finais bem-sucedidas, o servidor
usa os pesos globais finais para avaliar o teste limpo e as três corrupções.
Os mesmos pesos são usados nas quatro condições, em modo de avaliação, sem
treinamento adicional. O resultado limpo já calculado é reutilizado para sigma 0.
Não há avaliações com ruído nas rodadas anteriores nem em `val`.

O ruído atua sobre os pixels das imagens reais de `test`, não sobre seus embeddings:

```text
uint8 -> float32 [0,1] -> canais RGB -> N(0, sigma²) independente por pixel/canal
      -> clipping [0,1] -> resize bilinear 224x224 -> normalização ImageNet -> DINOv2
```

Para imagens de um canal, a repetição para RGB ocorre antes do ruído, para que
os canais recebam ruídos independentes. O caminho sigma 0 conserva o
pré-processamento original. Um gerador NumPy local usa `noise_seed`, preserva
as sementes globais do treino e produz o mesmo ruído independentemente do lote
de extração. Usar a mesma seed nas intensidades mantém o padrão gaussiano para
comparar seu efeito em escalas diferentes. Os quatro testes usam os mesmos
exemplos e rótulos, respeitando `limit_eval`.

Caches corrompidos têm nomes próprios contendo `gaussian_pre_resize_v3`, sigma exato e seed,
além do split/limite. Eles também armazenam sigma e seed no NPZ, que são conferidos
na leitura. O cache limpo `real_test_limit_<limite>.npz` nunca é usado como cache
de uma condição com sigma positivo. Mudar opções de robustez não altera a
assinatura dos dados de treino; muda somente a condição do cache corrompido.
O identificador `gaussian_pre_resize_v3` também impede reutilizar caches da ordem
anterior, que adicionava ruído após o redimensionamento.

`metric.json` contém um objeto com os campos `test_loss`, `test_accuracy`,
`test_balanced_accuracy` e `test_f1_macro` do teste limpo. Acrescenta
`robustness.noise`, `robustness.noise_seed` e `robustness.conditions`, uma lista de
quatro entradas com:

- `sigma`, `loss`, `accuracy`, `balanced_accuracy`, `f1_macro`;
- `accuracy_drop`, `balanced_accuracy_drop`, `f1_macro_drop`: valor limpo menos
  valor da condição, em escala absoluta (multiplique por 100 para pontos percentuais);
- `loss_increase`: loss da condição menos loss limpa.

Na condição limpa todas as diferenças são zero. Diferenças negativas indicam
melhora naquela condição; elas não são truncadas. O status `completed`, o
checkpoint final e `metric.json` são gravados após concluir também a robustez habilitada.
O último registro de `history.json` preserva esses mesmos resultados junto ao histórico da rodada final.

## FedAvg somente com dados reais

Para usar imagens reais, configure `"input_space": "images"` e `"use_synthetic": false`.
Para rodar somente com dados reais, execute `python3 federado.py`
nessa pasta: cada cliente treina a CNN diretamente em sua partição real do split `train`,
sem carregar o DINOv2, extrair embeddings, treinar CVAE/difusão ou criar `synthetic.npz`.
O particionamento, FedAvg, hiperparâmetros da CNN e avaliações reais em `val`/`test`
seguem o mesmo fluxo. A ponderação usa o número de imagens reais de cada cliente.

Para voltar ao fluxo sintético descrito abaixo, altere para `"use_synthetic": true`.
Configurações antigas sem esse campo mantêm o comportamento sintético.
Os modos usam diretórios de assinatura distintos; no modo de imagens reais, parâmetros de `generator`
são ignorados e podem ser omitidos. O modo real salva apenas os artefatos da execução em
`<output>/<assinatura>/runs/<execucao>/`: `config.json`, `history.json`, `metric.json` e `classifier.pt`.

## Execução

Use Python 3.11 em um ambiente virtual e instale `requirements.txt`.

```bash
python3 -m pip install -r requirements.txt
python3 federado.py
```

Para repetir o experimento completo em processos separados:

```bash
python3 experiment.py --runs 5
python3 experiment.py --runs 10 --base-seed 42 --output ./output/experiments
```

Para usar o Google Colab, abra `colab_experiments.ipynb`, selecione GPU e execute
as células na ordem. Envie `projeto_colab.zip` na célula de carregamento do projeto.
O notebook instala as dependências em Python 3.11, permite editar a configuração
e a quantidade de repetições e salva os resultados em
`Meu Drive/experimentos_cvae/<nome_do_experimento>/`.

O ZIP é uma cópia do código e do JSON no momento de sua preparação. Se mudar
esses arquivos, gere novamente o pacote a partir da raiz do projeto antes de
enviá-lo ao Colab:

```bash
python3 -m zipfile -c projeto_colab.zip *.py requirements.txt config_federado.json metadata
```

O arquivo chamado pelo executor é `federado.py`, que também aceita
`--config caminho/config.json`. `experiment.py` aceita esse mesmo argumento;
sem ele, usa `config_federado.json` ao lado do script. O comando sem `--runs`
faz cinco treinamentos sequenciais. Ele não modifica a configuração original.

Cada chamada cria um grupo novo em `<output>/experiments/<execucao>/`, ou no
diretório indicado por `--output`. A seed base (por padrão, `seed` da configuração)
sorteia seeds distintas e reproduzíveis para as repetições; `summary.json` registra
a lista completa antes do primeiro treinamento. Repetir a mesma seed base repete
a lista, mas cria saídas novas e refaz os treinamentos e dados sintéticos.

Cada `seed_<seed>/config.json` registra a configuração daquela repetição. Seu
diretório `output/` guarda os caches exclusivos e os resultados normais do
`federado.py`: `<assinatura>/runs/<execucao>/history.json`, `metric.json` e
`classifier.pt`. Nenhum cache sintético de outro treinamento é reutilizado.
Os caminhos de dados continuam relativos à configuração original; os pesos
congelados do backbone podem continuar usando o cache global do PyTorch.

O executor exige `limit_eval: 0`, preservando o teste oficial completo.
Particionamento dos clientes, geradores e classificador variam com a seed de
treinamento. As intensidades de ruído e `robustness.noise_seed` ficam fixas;
se a seed de ruído for omitida, usa-se a `seed` da configuração original.

O `summary.json` do grupo guarda as seeds, configurações e métricas de
cada repetição. `statistics.clean` contém loss, acurácia, acurácia balanceada e
F1 macro; `statistics.robustness.conditions` separa cada sigma. Cada estatística
contém `values`, `mean`, `std` e `n`. O desvio é amostral (`ddof=1`); com apenas
uma execução concluída, `std` é `null`.

O executor para no primeiro erro e mostra o traceback normal, sem iniciar as
próximas seeds. Ctrl+C também interrompe o grupo. O resumo é salvo antes do
primeiro treinamento e atualizado após cada execução concluída, preservando
as métricas já obtidas e a quantidade de treinamentos concluídos.

No Flautim, envie o pacote atualizado `cvae-diff-federado.zip`, com os arquivos
diretamente na raiz do ZIP. Ele usa a configuração de `experiment ` (nome com espaço
no final), que grava os resultados em `/output`. Os arquivos correspondentes da
raiz do repositório estão sincronizados com esse fluxo e configuração.
Submeta um novo job com os arquivos
atualizados; mudanças locais não alteram o código de um job já iniciado.

No modo de imagens sintéticas, cada execução inicia o Flower. Na primeira chamada de treino de cada cliente selecionado,
o próprio cliente obtém sua partição e treina CVAE + difusão para criar seu cache, se ele
ainda não existir. Nas chamadas seguintes, inclusive quando o Flower recria o cliente,
o cache em disco é reutilizado. Clientes não selecionados ainda não geram imagens.
`generator.dp.enabled` é `false` por padrão: o CVAE mantém seu treino Adam original.
Com `true`, Opacus 1.5.4 aplica clipping e ruído aos gradientes do encoder e decoder
completos, mantendo Adam com LR 0.001 e usando
`epsilon`, `delta`, `max_grad_norm`, as épocas e o lote já configurados. A amostragem
Poisson pode produzir lotes de tamanho variável, inclusive vazios. A difusão não recebe DP.
Normalização, validação, seleção do checkpoint e contagens dos rótulos continuam
sem mecanismos de privatização; esta opção protege somente as atualizações por gradiente.

As imagens reais são lidas diretamente do NPZ com `np.load`; o modo de embeddings cria os caches descritos acima.
Essa implementação carrega o split inteiro na RAM antes de aplicar `limit_train`,
`limit_eval` ou selecionar as imagens do cliente. Clientes simultâneos podem consumir
bastante memória, principalmente em 224x224.

## Parâmetros

Edite `config_federado.json`, sempre carregado da mesma pasta de `federado.py`.
Caminhos relativos são resolvidos a partir desse arquivo.

| Parâmetro | Efeito |
| --- | --- |
| `dataset`, `size`, `data` | MedMNIST e arquivo NPZ original |
| `num_clients` | Número de partições/clientes |
| `partition` | `iid` (embaralhamento aleatório) ou `dirichlet` (não-IID por classe) |
| `alpha` | Concentração Dirichlet; menor implica maior heterogeneidade |
| `min_client_size` | Mínimo de exemplos locais; erro se inviável |
| `seed` | Reproduz particionamento e sementes de treino/geração |
| `limit_train`, `limit_eval` | Subamostragem global para testes; zero usa tudo |
| `input_space` | `images`: CNN; `embeddings`: MLP sobre vetores DINOv2. Padrão: `images` |
| `use_synthetic` | `false`: dados reais; `true`: dados sintéticos na representação escolhida. Padrão: `true` |
| `rounds`, `fraction_fit`, `local_epochs` | Rodadas, participação e épocas da CNN |
| `batch_size`, `classifier_lr` | Lote e LR do classificador (CNN ou MLP) |
| `classifier_width` | Largura da CNN, usada somente com imagens |
| `mlp.hidden_dims`, `mlp.dropout`, `mlp.weight_decay` | Camadas ocultas, dropout e regularização AdamW no modo de embeddings |
| `robustness.enabled`, `robustness.sigmas`, `robustness.noise_seed` | Avaliação gaussiana opcional exclusivamente no teste final; desativada quando omitida |
| `device` | `auto` escolhe CUDA se disponível, senão CPU; aceita dispositivo explícito |
| `client_cpus`, `client_gpus` | Recursos Ray por cliente durante o Flower |
| `max_parallel_clients` | Máximo de clientes simultâneos; padrão 1 para reduzir o uso de RAM |
| `generator` | Backbone, CVAE, U-Net, treino, validação e amostragem |
| `generator.dp` | DP opcional do CVAE: `enabled: false`, `epsilon: 8.0`, `delta: 1e-5`, `max_grad_norm: 1.0` |

Para GPU, use `device: "cuda"` e `client_gpus: 1.0`. O Ray controla os recursos tanto da preparação local dos geradores quanto do treino da CNN.
O limite de paralelismo restringe as CPUs lógicas expostas ao Ray; cada cliente reserva
pelo menos uma CPU lógica. Com a configuração padrão, os cinco clientes executam em
sequência, mas todos continuam participando de cada rodada. Isso evita multiplicar
na RAM o carregamento do dataset, do backbone e da U-Net.
O limite não garante que um cliente isolado caiba na memória; nesse caso, reduza os
lotes do gerador ou aumente a RAM disponível. Aumente o paralelismo somente após medir
o pico de memória de um cliente.
A configuração atual usa CUDA e reserva uma GPU por cliente. Para executar em CPU,
use `device: "cpu"` e `client_gpus: 0.0`.
O início do log mostra o caminho da configuração, o dispositivo, a GPU disponível
no processo principal e o limite de clientes simultâneos. Se CUDA foi solicitada
e não houver GPU disponível, a execução termina antes de carregar os dados.
A primeira participação de cada cliente demora mais por incluir a geração. DINOv2 pode
baixar pesos na primeira execução. O teste completo exige dados e treinamento dos geradores.

No modo sintético ou de embeddings, antes de iniciar o Flower, `federado.py` carrega o backbone em CPU para preparar o cache
automático do PyTorch. Isso reproduz a ordem da referência, cujo servidor carrega DINOv2
na avaliação inicial, antes do treino dos clientes, e evita downloads simultâneos dos
mesmos pesos. ViT-S/14 usa a mesma chamada ao `torch.hub` e a mesma segunda tentativa
da referência; não é necessário enviar pesos manualmente quando o download HTTPS funciona.
Se ambas as tentativas falharem, o erro é propagado antes de iniciar a simulação.

O carregamento dos pesos, a transferência do backbone para o dispositivo e o primeiro
lote de embeddings registram início e conclusão com duração. Se uma dessas etapas
demorar mais de 120 segundos, `faulthandler` imprime a pilha de execução a cada
120 segundos para identificar a operação em espera. Essa mensagem de diagnóstico
não encerra o processo. Durante a extração, o progresso é registrado após o primeiro
lote, ao final e aproximadamente a cada 30 segundos, entre lotes.

Para um ensaio pequeno, use 2 clientes, `limit_train: 40`, `limit_eval: 20`, uma época para
cada gerador, uma rodada e poucos passos de amostragem. Isso verifica execução, não qualidade.

## Dados, contagens e avaliação

Os splits oficiais `train` e `val` são particionados separadamente. IID não força as mesmas proporções de classes;
é um embaralhamento aleatório com tamanhos quase iguais. O particionamento usa `IidPartitioner` e `DirichletPartitioner` do Flower Datasets,
com embaralhamento reproduzível pela seed. Dirichlet usa `min_partition_size` e
`self_balancing=True`, como na referência `dp-robustness-evaluation`; a biblioteca
repete o sorteio quando necessário para atingir o mínimo local.
`limit_eval` seleciona um subconjunto global de validação antes de sua divisão entre clientes.
A validação requer pelo menos um exemplo por cliente e usa mínimo local de um, pois não há
separação adicional nesse split. Seed e configuração fixas reproduzem a mesma partição
em todas as rodadas. A divisão de `val` não garante proporções idênticas às do treino local.

No modo de imagens sintéticas, cada gerador separa `generator.validation_fraction` dos dados locais por classe para selecionar
o CVAE e acompanhar a difusão. Pelo menos um exemplo de cada classe fica no treino. Classes
com um único exemplo ficam integralmente no treino. O fluxo pressupõe dados locais
suficientes para formar uma validação não vazia. O CVAE seleciona a menor perda de
validação e a difusão usa o EMA final. A contagem sintética usa a partição local
completa, incluindo seu holdout: 10 rótulos A e 7 B produzem exatamente 10 imagens A e 7 B.
Classes ausentes não são geradas. Não há balanceamento nem mistura com imagens reais na CNN.
O treinamento segue os módulos originais: o CVAE usa amostragem aleatória na validação e
a difusão descarta o último lote incompleto quando já há lotes completos. O embaralhamento
dos rótulos na geração muda somente a ordem das classes.

FedAvg pondera pelo número de exemplos usados no treino local. A CNN de imagens usa
normalização em [-1, 1]. O servidor avalia no split oficial `val` a cada rodada (incluindo
rodada zero) e em `test` somente no fim; esses splits nunca treinam os geradores ou a CNN.
A avaliação centralizada e a avaliação local dos clientes calculam:

- `accuracy`: proporção de exemplos classificados corretamente.
- `balanced_accuracy`: média do recall das classes presentes nos rótulos reais.
- `f1_macro`: média do F1 das classes presentes nos rótulos reais, com o mesmo peso por classe.

As métricas são calculadas sobre a matriz de confusão de todo o split, sem fazer média
das métricas de cada lote. A política para classes ausentes segue `dp-robustness-evaluation`.
Os valores ficam entre 0 e 1. A validação retorna as três métricas ao Flower a cada rodada;
o checkpoint final não representa seleção pelo melhor teste.
Após a agregação de cada rodada, todos os clientes avaliam os pesos globais em sua própria
partição real de `val`, inclusive clientes que não participaram do treino naquela rodada.
`FlowerClient.evaluate()` não prepara geradores nem carrega imagens sintéticas: essa
avaliação é independente do holdout interno do gerador. A rodada zero tem apenas avaliação
centralizada. As métricas locais ficam separadas por cliente, sem média de F1 ou de acurácia
balanceada entre clientes. Somente a perda local tem uma média ponderada retornada ao Flower.
`history.json` inclui `train_loss` ponderada, número de clientes e falhas por rodada,
além de `val_loss`, `val_accuracy`, `val_balanced_accuracy`, `val_f1_macro` e, ao final,
`test_loss`, `test_accuracy`, `test_balanced_accuracy`, `test_f1_macro`.
O campo `client_validation` de cada rodada contém entradas `client_000`, `client_001`, etc.,
cada uma com `num_examples`, `loss`, `accuracy`, `balanced_accuracy` e `f1_macro`.
Os estados são `initial`, `trained`, `completed` ou `failed`. Uma falha de treino ou avaliação
de cliente, ou rodada sem resultados, interrompe o experimento e registra `failed`.
O teste centralizado e o checkpoint final só são produzidos após as avaliações locais
da última rodada terminarem com sucesso. O histórico completo fica em `history.json`.
`metric.json` contém somente `test_loss`, `test_accuracy`, `test_balanced_accuracy` e
`test_f1_macro` do modelo final, além de `robustness` quando habilitado. Não contém
rodadas, perdas de treino ou validações locais/centralizadas. Esse arquivo só é criado
ao concluir a avaliação final; execuções interrompidas mantêm apenas o histórico disponível.

## Artefatos e cache de imagens sintéticas

```text
/output/<assinatura>/
  client_000/
    synthetic.npz          # images uint8 NHW/NHWC, labels int64 N
  client_001/...
  runs/<execucao>/
    config.json
    history.json          # histórico completo por rodada
    metric.json           # avaliação final limpa e com ruído, se habilitado
    classifier.pt
```

A assinatura inclui SHA-256 do NPZ, modo de treino, parâmetros de particionamento e código do pipeline.
No modo sintético, inclui também os parâmetros e código do gerador.
O cache diferencia DP ativada/desativada e os parâmetros de privacidade.
Mudanças nesses itens criam outro cache. Alterar rodadas ou LR da CNN reutiliza as mesmas imagens.
Cada cliente mantém apenas `synthetic.npz`. Embeddings, CVAE, difusão e seus históricos
ficam em memória durante a preparação, sem arquivos auxiliares nem checkpoints locais.
Se a execução cair antes de concluir o cache, o cliente extrai os embeddings e treina
os geradores novamente. Se o cache estiver completo, as rodadas seguintes o reutilizam.

Cada execução federada salva somente `config.json`, `history.json`, `metric.json` e `classifier.pt`.
`artefatos.py` protege essas gravações e o cache sintético contra escritas parciais;
os temporários são removidos ao terminar. Não execute duas simulações simultâneas
sobre a mesma assinatura. O treinamento centralizado mantém seus arquivos originais.

As interfaces Flower seguem a [documentação da versão 1.18](https://flower.ai/docs/framework/1.18/en/tutorial-series-get-started-with-flower-pytorch.html).

## Verificação local

```bash
python3 -m unittest discover -s tests -v
```

Os testes desta pasta usam dados artificiais e substituem somente o extrator DINOv2,
sem baixar pesos. Exercitam treino real de CVAE/MLP em CPU, contagens por classe,
reutilização e validação dos caches, os quatro modos de treino e duas rodadas do
servidor FedAvg com avaliações locais/centralizadas e checkpoint recarregável.
O transporte Ray não faz parte desse teste. Qualidade exige executar o experimento
MedMNIST no Flautim; os testes verificam o funcionamento do pipeline.

O particionamento permanece em `federado_dados.py`, chamado por `client.py` através de
`load_client_partition()`, que solicita diretamente `partitioner.load_partition(cid)`.
Nesta simulação o NPZ real é compartilhado e cada processo reproduz a divisão usando a
mesma seed; apenas sua partição é passada ao gerador. Isso ainda não
constitui armazenamento isolado de dados em máquinas diferentes. O servidor não prepara geradores.
